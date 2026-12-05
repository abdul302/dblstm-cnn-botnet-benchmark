
# code -> (family, capture folder, total flows from the IoT-23 index)
SCEN = {1: ("Mirai", "CTU-IoT-Malware-Capture-34-1", 23_146), 2: ("Mirai", "CTU-IoT-Malware-Capture-43-1", 67_321_810),
        3: ("Mirai", "CTU-IoT-Malware-Capture-44-1", 238), 4: ("Mirai", "CTU-IoT-Malware-Capture-49-1", 5_410_562),
        5: ("Mirai", "CTU-IoT-Malware-Capture-52-1", 19_781_379), 6: ("Torii", "CTU-IoT-Malware-Capture-20-1", 3_210),
        7: ("Torii", "CTU-IoT-Malware-Capture-21-1", 3_287), 8: ("Trojan", "CTU-IoT-Malware-Capture-42-1", 4_427),
        9: ("Gagfyt", "CTU-IoT-Malware-Capture-60-1", 3_581_029), 10: ("Kenjiro", "CTU-IoT-Malware-Capture-17-1", 54_659_864),
        11: ("Okiru", "CTU-IoT-Malware-Capture-36-1", 13_645_107), 12: ("Kenjiro", "CTU-IoT-Malware-Capture-33-1", 54_454_592),
        13: ("Hakai", "CTU-IoT-Malware-Capture-8-1", 10_404), 14: ("Mirai", "CTU-IoT-Malware-Capture-35-1", 10_447_796),
        15: ("Mirai", "CTU-IoT-Malware-Capture-48-1", 3_394_347), 16: ("IRCBot", "CTU-IoT-Malware-Capture-39-1", 73_568_982),
        17: ("Mirai", "CTU-IoT-Malware-Capture-7-1", 11_454_723), 18: ("Hajime", "CTU-IoT-Malware-Capture-9-1", 6_378_294),
        19: ("Muhstik", "CTU-IoT-Malware-Capture-3-1", 156_104), 20: ("HideAndSeek", "CTU-IoT-Malware-Capture-1-1", 1_008_749),
        21: ("Benign", "CTU-Honeypot-Capture-7-1", 139), 22: ("Benign", "CTU-Honeypot-Capture-4-1", 461),
        23: ("Benign", "CTU-Honeypot-Capture-5-1", 1_383)}
ZEEK_COLS = ["ts", "uid", "orig_h", "orig_p", "resp_h", "resp_p", "proto", "service", "duration", "orig_bytes",
             "resp_bytes", "conn_state", "local_orig", "local_resp", "missed_bytes", "history", "orig_pkts",
             "orig_ip_bytes", "resp_pkts", "resp_ip_bytes", "tunnel_parents", "label", "detail"]
NUMS = ["duration", "orig_bytes", "resp_bytes", "missed_bytes", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes"]
CONTEXT_COLS = ["log_dt_prev", "first_of_host", "same_dst_prev"]
DESIGN_NAMES = {"A": "unseen malware family", "B": "temporal split, all captures seen"}
def GROUP_NAME(code): return f"{SCEN[code][1].replace('CTU-IoT-Malware-Capture-', 'M').replace('CTU-Honeypot-Capture-', 'H')}-{SCEN[code][0]}"
FAMILIES = []                        # filled after loading (families with enough malicious flows)

SKIP_EXT = (".pcap", ".pcapng", ".zip", ".gz", ".tgz", ".tar", ".7z", ".md", ".html", ".json", ".png", ".jpg", ".pdf")

def capture_of(path):
    """Capture code from a file path, e.g. .../CTU-IoT-Malware-Capture-34-1/bro/conn.log.labeled -> 1."""
    m = re.search(r"(?i)(malware|honeypot)?[-_ ]?capture[-_ ](\d+)[-_ ](\d+)", path)
    if not m: return None
    kind = "Honeypot" if (m.group(1) or "").lower() == "honeypot" or (
        m.group(1) is None and "honeypot" in path.lower()) else "Malware"
    for s, (_, folder, _) in SCEN.items():
        if folder.endswith(f"{kind}-Capture-{m.group(2)}-{m.group(3)}"): return s
    return None

def count_lines(path, chunk=1 << 26):
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            n += b.count(b"\n")
    return n

def identify_by_rows(files, todo):
    """Files whose names do not show the capture (e.g. dataset1.csv) are matched to the
    IoT-23 captures by row count (every capture has a different size; copies differ by
    at most the 8 Zeek header lines). Counts are cached in CACHE_DIR."""
    from scipy.optimize import linear_sum_assignment
    os.makedirs(CACHE_DIR, exist_ok=True); cpath = os.path.join(CACHE_DIR, "row_counts.json")
    counts = json.load(open(cpath)) if os.path.exists(cpath) else {}
    for f in files:
        if f not in counts:
            t0 = time.time(); counts[f] = count_lines(f); json.dump(counts, open(cpath, "w"))
            print(f"   counted {os.path.basename(f):16s} {counts[f]:>12,} lines | {time.time() - t0:.0f}s", flush=True)
    n = np.array([counts[f] for f in files], float); tot = np.array([SCEN[s][2] for s in todo], float)
    r, c = linear_sum_assignment(np.abs(np.log1p(n)[:, None] - np.log1p(tot)[None, :]))
    out = {}; report("   matched by row count (file rows vs IoT-23 index rows):")
    for i, j in zip(r, c):
        s = todo[j]; out[s] = files[i]
        flag = "" if abs(n[i] - tot[j]) <= 10 else "   <-- CHECK (sizes differ)"
        report(f"     {os.path.basename(files[i]):16s} {int(n[i]):>12,} -> {SCEN[s][1]:30s} {int(tot[j]):>12,} {SCEN[s][0]}{flag}")
    return out

def find_local():
    """Search IOT23_DIR (all sub-folders) first, then RAW_SEARCH_ROOT, for one Zeek
    conn.log.labeled file per capture. A file named *conn.log.labeled* wins; otherwise
    the largest plain-text file of that capture folder is used."""
    cands = {}
    roots = [r for r in [IOT23_DIR, RAW_SEARCH_ROOT] if r and os.path.isdir(r)]
    for root in roots:
        pats = ["*"] if root == IOT23_DIR else ["*conn.log.labeled*"]
        for pat in pats:
            for f in glob.glob(os.path.join(root, "**", pat), recursive=True):
                if os.path.isdir(f) or f.lower().endswith(SKIP_EXT): continue
                s = capture_of(f)
                if s is None: continue
                score = (root == IOT23_DIR, "conn.log.labeled" in os.path.basename(f).lower(), os.path.getsize(f))
                if s not in cands or score > cands[s][0]: cands[s] = (score, f)
        if root == IOT23_DIR and cands: break
    out = {s: f for s, (_, f) in cands.items()}
    if len(out) < len(SCEN) and os.path.isdir(IOT23_DIR):          # e.g. dataset1.csv ... dataset23.csv
        rest = [f for f in sorted(glob.glob(os.path.join(IOT23_DIR, "**", "*"), recursive=True))
                if os.path.isfile(f) and f.lower().endswith((".csv", ".labeled", ".log", ".txt"))
                and f not in out.values()]
        if rest: out.update(identify_by_rows(rest, [s for s in SCEN if s not in out]))
    for s in sorted(out): print(f"  found capture {SCEN[s][1]:30s} -> {out[s]} ({os.path.getsize(out[s]) / 1e6:,.0f} MB)")
    miss = [SCEN[s][1] for s in SCEN if s not in out]
    if miss: print(f"  NOT found locally: {miss}" + (" (will try download)" if TRY_DOWNLOAD else ""))
    gz = glob.glob(os.path.join(IOT23_DIR, "**", "*.gz"), recursive=True) if os.path.isdir(IOT23_DIR) else []
    if gz and miss: print(f"  NOTE: {len(gz)} compressed .gz files were skipped; Kaggle datasets are normally unpacked.")
    return out

class Source:
    """Byte-range reader over a local file or an HTTP URL (Range requests)."""
    def __init__(self, path):
        self.path, self.url = path, path.startswith("http")
        if self.url:
            req = urllib.request.Request(path, method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as r: self.size = int(r.headers.get("Content-Length", 0))
        else:
            self.size = os.path.getsize(path)
    def read(self, off, n):
        if not self.url:
            with open(self.path, "rb") as f: f.seek(off); return f.read(n)
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.path, headers={"Range": f"bytes={off}-{off + n - 1}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                    if r.status == 200 and off > 0: data = data[off:off + n]      # server ignored Range
                    return data
            except Exception as e:
                print(f"     retry {attempt + 1}: {e}"); time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"could not read {self.path}")

NAME_FIX = {"id.orig_h": "orig_h", "id.orig_p": "orig_p", "id.resp_h": "resp_h", "id.resp_p": "resp_p",
            "detailed-label": "detail", "detailed_label": "detail", "detailedlabel": "detail"}

def header_names(first, sep):
    """Column names from a header line (CSV copies); None if the line is data."""
    low = first.lower()
    if first.startswith("#fields"):
        cols = first.split("\t")[1:]
    elif ("label" in low and ("orig" in low or "proto" in low)):
        cols = first.split(sep)
    else:
        return None
    out = []
    for c in cols:
        c = c.strip().strip('"').lower()
        if "tunnel_parents" in c and "label" in c:
            out.append("__merged__")                     # 'tunnel_parents   label   detailed-label' in one column
        else:
            out.append(NAME_FIX.get(c, c.replace("id.", "")))
    return out

def parse_block(text, sep, names, header=None):
    if sep == "\t": text = text.replace("   ", "\t")                 # last 3 Zeek fields use 3 spaces
    lines = [l for l in text.split("\n") if l and not l.startswith("#") and "orig_h" not in l[:200]
             and not (header and "label" in l.lower()[:400] and "proto" in l.lower()[:400])]
    if not lines: return None
    if header is None:
        return pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=None, names=names,
                           usecols=range(len(names)), na_values=["-", "(empty)"], keep_default_na=False,
                           on_bad_lines="skip", dtype=str, engine="c")
    hn = [h if h else f"col{k}" for k, h in enumerate(header)]
    hn = [h if hn.count(h) == 1 else f"{h}_{k}" for k, h in enumerate(hn)]
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=None, names=hn, usecols=range(len(hn)),
                     na_values=["-", "(empty)"], keep_default_na=False, on_bad_lines="skip", dtype=str, engine="c")
    if "__merged__" in df.columns:
        parts = df["__merged__"].fillna("").str.split(r"\s+", n=2, expand=True).reindex(columns=[0, 1, 2])
        df["tunnel_parents"], df["label"], df["detail"] = parts[0], parts[1], parts[2]
    for c in names:
        if c not in df.columns: df[c] = np.nan
    return df[names]

def read_capture(s, path):
    src = Source(path)
    head = src.read(0, min(src.size, 1 << 20)).decode("latin1", "replace")
    first = next((l for l in head.split("\n") if l and (not l.startswith("#") or l.startswith("#fields"))), "")
    sep = "|" if "|" in first else ("," if first.count(",") > 10 else "\t")
    header = header_names(first, sep) if not first.startswith("#fields") else None
    body = [l for l in head.split("\n")[1:] if l and not l.startswith("#")][:-1]
    avg = max(60, int(np.mean([len(l) + 1 for l in body[:2000]]))) if body else 150
    est_rows = src.size / avg
    if est_rows <= MAX_ROWS_PER_SCEN * 1.05:
        offsets, blen = [0], src.size
    else:
        blen = int(MAX_ROWS_PER_SCEN * avg / N_BLOCKS)
        offsets = [int(k * (src.size - blen) / (N_BLOCKS - 1)) for k in range(N_BLOCKS)]
    parts = []
    for b, off in enumerate(offsets):
        raw = src.read(off, blen).decode("latin1", "replace")
        if off > 0: raw = raw[raw.find("\n") + 1:]                      # drop the cut first line
        if off + blen < src.size: raw = raw[:raw.rfind("\n")]          # drop the cut last line
        d = parse_block(raw, sep, ZEEK_COLS, header)
        if d is None or d.empty: continue
        d["seg"] = b; parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    return df, len(offsets) > 1, src.size

def synthetic_capture(s, rng):
    fam = SCEN[s][0]; rows = []; t0 = 1.5e9 + s * 1e5
    for h in range(4):
        mal = fam != "Benign" and h < 2; n = int(rng.integers(200, 500))
        ts = t0 + rng.exponential(0.2 if mal else 4, n).cumsum()
        pk = rng.poisson(2 if mal else 9, n) + 1
        rows.append(pd.DataFrame({"ts": ts.astype(str), "orig_h": f"192.168.{s}.{h}",
                                  "resp_h": [f"8.8.{k}.1" for k in rng.integers(0, 200 if mal else 15, n)],
                                  "proto": rng.choice(["tcp", "udp"], n), "service": rng.choice([None, "dns", "http"], n),
                                  "duration": rng.exponential(0.5 if mal else 3, n).astype(str),
                                  "orig_bytes": (pk * 40).astype(str), "resp_bytes": (pk * rng.integers(0, 300 if mal else 900, n)).astype(str),
                                  "conn_state": rng.choice(["S0", "SF", "REJ", "OTH"] if mal else ["SF", "S1", "OTH"], n),
                                  "missed_bytes": "0", "history": rng.choice(["S", "ShAdDaf", "Dd", "ShR"], n),
                                  "orig_pkts": pk.astype(str), "orig_ip_bytes": (pk * 60).astype(str),
                                  "resp_pkts": (pk // 2).astype(str), "resp_ip_bytes": (pk * 50).astype(str),
                                  "label": "Malicious" if mal else "Benign",
                                  "detail": "PartOfAHorizontalPortScan" if mal else None, "seg": 0}))
    return pd.concat(rows, ignore_index=True)

def load_flows():
    if not SMOKE_TEST:
        hits = [h for root in [CACHE_DIR, CACHE_SEARCH_ROOT] for h in
                sorted(glob.glob(os.path.join(root, "**", "iot23_flows_host_seq.pkl"), recursive=True))]
        if hits:
            print(f"Reusing flow cache {hits[0]} (no download needed)"); flows = pd.read_pickle(hits[0])
            set_families(flows); return flows, "host_seq"
    local = {} if SMOKE_TEST else find_local()
    report(f"IoT-23: local conn.log.labeled copies found for {len(local)}/23 captures")
    rng = np.random.default_rng(SEED); parts = []
    for s in sorted(SCEN):
        fam, folder, total = SCEN[s]; t0 = time.time()
        if SMOKE_TEST:
            df, sampled, size = synthetic_capture(s, rng), False, 0
        else:
            path = local.get(s) or (f"{BASE_URL}/{folder}/bro/conn.log.labeled" if TRY_DOWNLOAD else None)
            if path is None: report(f"  {folder}: not found, skipped"); continue
            try:
                df, sampled, size = read_capture(s, path)
            except Exception as e:
                report(f"  {folder}: FAILED ({e}), skipped"); continue
        n_read = len(df)
        lab = df["label"].astype(str).str.strip().str.lower()
        y = np.where(lab.str.startswith("malicious"), 1, np.where(lab.str.startswith("benign"), 0, -1))
        df = df[y >= 0].copy(); df["y"] = y[y >= 0]
        df["ts"] = pd.to_numeric(df["ts"], errors="coerce"); df = df.dropna(subset=["ts"])
        for c in NUMS: df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
        for c in ["proto", "service", "conn_state", "history"]: df[c] = df[c].fillna("-").astype(str)
        df["scen"] = s; df["fam"] = fam
        df["pos"] = df["ts"].rank(method="first", pct=True).values
        df["hkey"] = df["seg"].astype(str) + "|" + df["orig_h"].astype(str)
        df = df.sort_values(["hkey", "ts"], kind="mergesort")
        same = df["hkey"].values[1:] == df["hkey"].values[:-1]
        dt = np.r_[np.nan, np.diff(df["ts"].values)]; dt[1:][~same] = np.nan
        df["dt_prev"] = dt.astype(np.float32)
        sd = np.r_[False, df["resp_h"].values[1:] == df["resp_h"].values[:-1]]; sd[1:][~same] = False
        df["same_dst_prev"] = sd.astype(np.float32)
        df["host_pos"] = df.groupby("hkey", sort=False).cumcount().values
        tgt = np.zeros(len(df), bool)
        for c in (0, 1):
            ii = np.where(df["y"].values == c)[0]
            tgt[rng.choice(ii, size=min(MAX_PER_SCEN_CLASS, len(ii)), replace=False)] = True
        df["target"] = tgt
        keep = ["scen", "fam", "y", "pos", "host_pos", "dt_prev", "same_dst_prev", "target", "detail",
                "proto", "service", "conn_state", "history"] + NUMS
        df = df[keep].reset_index(drop=True)
        for c in ["fam", "detail", "proto", "service", "conn_state", "history"]: df[c] = df[c].astype("category")
        parts.append(df)
        report(f"  {s:2d} {folder:30s} {fam:11s}: read {n_read:>8,} flows"
               + (f" ({N_BLOCKS} blocks of {total:,})" if sampled else "")
               + f" | benign {int((df.y == 0).sum()):>7,} malicious {int((df.y == 1).sum()):>7,} | targets {int(tgt.sum()):,}"
               + f" | {time.time() - t0:.0f}s")
    flows = pd.concat(parts, ignore_index=True)
    for c in ["fam", "detail", "proto", "service", "conn_state", "history"]: flows[c] = flows[c].astype(str).astype("category")
    os.makedirs(CACHE_DIR, exist_ok=True)
    flows.to_pickle(os.path.join(CACHE_DIR, f"iot23_flows_host_seq{'_smoke' if SMOKE_TEST else ''}.pkl"))
    mal = flows[flows.y == 1]
    lines = [f"  {f:11s} {dict(g['detail'].astype(str).value_counts().head(3))}"
             for f, g in mal.groupby(mal["fam"].astype(str))]
    report("Top detailed labels of malicious flows per family:\n" + "\n".join(lines))
    set_families(flows)
    return flows, "host_seq"

def set_families(flows):
    global FAMILIES
    t = flows[flows.target & (flows.y == 1)].groupby("fam", observed=True).size()
    FAMILIES = [f for f in dict.fromkeys(v[0] for v in SCEN.values())
                if f != "Benign" and t.get(f, 0) >= (A_MIN_ATTACK if not SMOKE_TEST else 50)]
    report(f"Design A test families (>= {A_MIN_ATTACK} malicious targets): {FAMILIES}")

HIST = "ShADadFfRrTtWw^"
class FlowEncoder:
    def __init__(self, mode, min_count=20): self.mode, self.min_count = mode, min_count
    def fit(self, df):
        vc = lambda c: df[c].astype(str).value_counts()
        self.proto = [k for k, v in vc("proto").items() if v >= self.min_count]
        self.service = [k for k, v in vc("service").items() if v >= self.min_count][:15]
        self.state = [k for k, v in vc("conn_state").items() if v >= self.min_count]
        return self
    def transform(self, df):
        g = lambda c: np.nan_to_num(df[c].values.astype(np.float64), nan=0.0).clip(0, None)
        dur, ob, rb, mb = g("duration"), g("orig_bytes"), g("resp_bytes"), g("missed_bytes")
        op, oib, rp, rib = g("orig_pkts"), g("orig_ip_bytes"), g("resp_pkts"), g("resp_ip_bytes")
        cols = {"log_dur": np.log1p(dur), "log_orig_bytes": np.log1p(ob), "log_resp_bytes": np.log1p(rb),
                "log_missed": np.log1p(mb), "log_orig_pkts": np.log1p(op), "log_resp_pkts": np.log1p(rp),
                "log_orig_ip_bytes": np.log1p(oib), "log_resp_ip_bytes": np.log1p(rib),
                "orig_bpp": np.log1p(oib / np.maximum(op, 1)), "resp_bpp": np.log1p(rib / np.maximum(rp, 1)),
                "byte_ratio": oib / np.maximum(oib + rib, 1), "pkt_ratio": op / np.maximum(op + rp, 1),
                "log_pkt_rate": np.log1p((op + rp) / (dur + 1e-3)),
                "dur_missing": df["duration"].isna().values.astype(float),
                "bytes_missing": df["orig_bytes"].isna().values.astype(float)}
        dt = df["dt_prev"].values.astype(np.float64)
        cols["log_dt_prev"] = np.where(np.isnan(dt), -1.0, np.log1p(np.clip(dt, 0, None)))
        cols["first_of_host"] = np.isnan(dt).astype(float)
        cols["same_dst_prev"] = df["same_dst_prev"].values
        h = df["history"].astype(str).replace("-", "")
        cols["hist_len"] = np.log1p(h.str.len().values.astype(float))
        for ch in HIST: cols[f"hist_{ch}"] = h.str.contains(ch, regex=False).values.astype(float)
        for name, col, vocab in [("proto", "proto", self.proto), ("service", "service", self.service),
                                 ("state", "conn_state", self.state)]:
            v = df[col].astype(str).values
            for k in vocab: cols[f"{name}={k}"] = (v == k).astype(float)
            cols[f"{name}=other"] = (~np.isin(v, vocab)).astype(float)
        self.names = list(cols)
        return np.column_stack([cols[k] for k in self.names]).astype(np.float32)

def base_experiments(flows):
    fam, tgt, scen = flows["fam"].astype(str).values, flows["target"].values, flows["scen"].values
    honey = fam == "Benign"
    pr = flows.groupby(["scen", "y"])["pos"].rank(method="first", pct=True).values
    base = []
    if RUN_A and len(FAMILIES) >= 3:
        h_tr, h_va, h_te = honey & (pr < SPLIT[0]), honey & (pr >= SPLIT[0]) & (pr < SPLIT[1]), honey & (pr >= SPLIT[1])
        for i, f in enumerate(FAMILIES):
            v = FAMILIES[(i + 1) % len(FAMILIES)]
            fit = ~honey & ~np.isin(fam, [f, v]) | h_tr
            base.append({"exp": f"A_{f}", "design": "A", "fit_rows": np.where(fit)[0], "train": np.where(fit & tgt)[0],
                         "val": np.where(((fam == v) | h_va) & tgt)[0], "test": np.where(((fam == f) | h_te) & tgt)[0],
                         "note": f"unseen test family {f}, val family {v}, train other captures + benign honeypots"})
    if RUN_B:
        fit = pr < SPLIT[0]
        base.append({"exp": "B_temporal", "design": "B", "fit_rows": np.where(fit)[0], "train": np.where(fit & tgt)[0],
                     "val": np.where((pr >= SPLIT[0]) & (pr < SPLIT[1]) & tgt)[0], "test": np.where((pr >= SPLIT[1]) & tgt)[0],
                     "note": f"temporal: per capture+class first {SPLIT[0]:.0%} train, next val, last {1 - SPLIT[1]:.0%} test"})
    return base

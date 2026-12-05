NUM_RAW = ["dur", "stos", "dtos", "tot_pkts", "tot_bytes", "src_bytes"]
RAW_RENAME = {"StartTime": "starttime", "Dur": "dur", "Proto": "proto", "SrcAddr": "srcaddr",
              "Dir": "dir", "DstAddr": "dstaddr", "State": "state", "sTos": "stos", "dTos": "dtos",
              "TotPkts": "tot_pkts", "TotBytes": "tot_bytes", "SrcBytes": "src_bytes", "Label": "label"}

def map_label(lab):
    lab = lab.astype(str)
    bot = lab.str.contains("From-Botnet", regex=False)
    nor = lab.str.contains("From-Normal", regex=False)
    y = pd.Series(-1, index=lab.index)
    y[nor] = 0; y[bot] = 1
    if BACKGROUND == "normal":
        y[(y == -1) & lab.str.contains("Background", regex=False)] = 0
    other = (y == -1) & (lab.str.contains("Botnet", regex=False) | lab.str.contains("Normal", regex=False))
    return y.values, lab[other].value_counts()

def scen_of_raw(path):
    b = os.path.basename(path)
    for s, (_, _, date) in SCEN.items():
        if re.search(rf"capture{re.escape(date)}\.binetflow", b): return s
    parent = os.path.basename(os.path.dirname(path))
    return int(parent) if parent.isdigit() and 1 <= int(parent) <= 13 else None

def find_raw():
    found = {}
    for root in [RAW_SEARCH_ROOT, RAW_DOWNLOAD_DIR]:
        for f in glob.glob(os.path.join(root, "**", "*binetflow*"), recursive=True):
            if f.endswith(".parquet") or os.path.isdir(f): continue
            s = scen_of_raw(f)
            if s and s not in found: found[s] = f
    return found

def download_raw(missing):
    os.makedirs(RAW_DOWNLOAD_DIR, exist_ok=True)
    for s in missing:
        fam, cap, date = SCEN[s]
        url = (f"https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-{cap}/"
               f"detailed-bidirectional-flow-labels/capture{date}.binetflow")
        dst = os.path.join(RAW_DOWNLOAD_DIR, f"capture{date}.binetflow")
        try:
            print(f"  downloading scenario {s}: {url}", flush=True)
            t0 = time.time(); urllib.request.urlretrieve(url, dst + ".part"); os.replace(dst + ".part", dst)
            print(f"     {os.path.getsize(dst) / 1e6:.0f} MB in {time.time() - t0:.0f}s", flush=True)
        except Exception as e:
            print(f"     FAILED: {e}"); return False
    return True

def read_raw(path):
    df = pd.read_csv(path, low_memory=False)
    df = df.rename(columns={c: RAW_RENAME.get(c.strip(), c.strip()) for c in df.columns})
    return df[[c for c in RAW_RENAME.values() if c in df.columns]]

def read_parquet(s):
    f = [p for p in glob.glob(os.path.join(PARQUET_DIR, "*.parquet"))
         if re.match(rf"^{s}-", os.path.basename(p))]
    assert f, f"no parquet for scenario {s} in {PARQUET_DIR}"
    df = pd.read_parquet(f[0])
    return df[[c for c in ["dur", "proto", "dir", "state", "stos", "dtos", "tot_pkts",
                           "tot_bytes", "src_bytes", "label"] if c in df.columns]]

def synthetic_scenario(s, rng, mode):
    n_h = 6; rows = []
    t = 0.0
    for h in range(n_h):
        bot = h < 2
        n = rng.integers(300, 600)
        gap = rng.exponential(0.5 if bot else 3.0, n).cumsum()
        dst = rng.integers(0, 3 if bot else 30, n)
        pk = rng.poisson(3 if bot else 12, n) + 1
        rows.append(pd.DataFrame({
            "starttime": pd.Timestamp("2011-08-10") + pd.to_timedelta(t + gap, unit="s"),
            "srcaddr": f"10.0.{s}.{h}", "dstaddr": [f"8.8.{d}.1" for d in dst],
            "dur": rng.exponential(1 if bot else 4, n), "proto": rng.choice(["tcp", "udp", "icmp"], n),
            "dir": rng.choice(["->", "<->", "?>"], n),
            "state": rng.choice(["S_RA", "SR_SA", "CON", "INT", "SRPA_FSPA"], n),
            "stos": 0.0, "dtos": rng.choice([0.0, np.nan], n), "tot_pkts": pk,
            "tot_bytes": pk * rng.integers(60, 900 if bot else 1400, n),
            "label": f"flow=From-Botnet-V{s}-x" if bot else f"flow=From-Normal-V{s}-y"}))
        rows[-1]["src_bytes"] = (rows[-1]["tot_bytes"] * rng.uniform(0.2, 0.9 if bot else 0.6, n)).astype(int)
    bg = rows[-1].sample(200, random_state=s).copy(); bg["label"] = "flow=Background-UDP-Established"
    df = pd.concat(rows + [bg], ignore_index=True).sample(frac=1, random_state=s)
    if mode == "flow": df = df.drop(columns=["starttime", "srcaddr", "dstaddr"])
    return df

def load_flows():
    """One table of labelled flows (Background dropped). In host_seq mode rows are
    sorted by scenario, source host, start time."""
    if not SMOKE_TEST:
        for m in (["host_seq", "flow"] if MODE == "auto" else [MODE]):
            hits = [h for root in [CACHE_DIR, CACHE_SEARCH_ROOT] for h in
                    sorted(glob.glob(os.path.join(root, "**", f"flows_{m}_{BACKGROUND}.pkl"), recursive=True))]
            if hits:
                print(f"Reusing attached flow cache {hits[0]} (no download needed)")
                return pd.read_pickle(hits[0]), m
    raw = {} if SMOKE_TEST else find_raw()
    mode = MODE
    if not SMOKE_TEST and mode in ("auto", "host_seq") and len(raw) < 13:
        missing = [s for s in SCEN if s not in raw]
        print(f"Raw .binetflow found for {len(raw)}/13 scenarios; missing {missing}")
        if TRY_DOWNLOAD and download_raw(missing): raw = find_raw()
    if mode == "auto":
        mode = "host_seq" if (SMOKE_TEST or len(raw) == 13) else "flow"
    if mode == "host_seq" and not SMOKE_TEST and len(raw) < 13:
        raise RuntimeError("MODE='host_seq' but raw files are missing. Add them or set MODE='flow'.")
    cache = os.path.join(CACHE_DIR, f"flows_{mode}_{BACKGROUND}{'_smoke' if SMOKE_TEST else ''}.pkl")
    if os.path.exists(cache):
        print(f"Loaded cached flows from {cache}"); return pd.read_pickle(cache), mode
    report(f"INPUT MODE: {mode}" + ("" if mode == "host_seq" else
           "  (no IP/time in the parquet -> no host sequences; features read as a sequence)"))
    rng = np.random.default_rng(SEED); parts = []
    for s in sorted(SCEN):
        t0 = time.time()
        df = (synthetic_scenario(s, rng, mode) if SMOKE_TEST else
              read_raw(raw[s]) if mode == "host_seq" else read_parquet(s))
        n_all = len(df)
        y, other = map_label(df["label"])
        df = df[y >= 0].copy(); df["y"] = y[y >= 0]
        if len(other): report(f"  scenario {s}: dropped non-From labels mentioning Botnet/Normal: "
                              f"{dict(other.head(8))}")
        df["scen"] = s; df["fam"] = SCEN[s][0]
        for c in NUM_RAW: df[c] = pd.to_numeric(df[c], errors="coerce")
        for c in ["proto", "dir", "state"]: df[c] = df[c].astype(str).str.strip()
        if mode == "host_seq":
            df["starttime"] = pd.to_datetime(df["starttime"], format="mixed", errors="coerce")
            df = df.dropna(subset=["starttime"])
            df["pos"] = df["starttime"].rank(method="first", pct=True).values
            df = df.sort_values(["srcaddr", "starttime"], kind="mergesort")
            ts = df["starttime"].values.astype("datetime64[us]").astype(np.int64) / 1e6
            same_host = (df["srcaddr"].values[1:] == df["srcaddr"].values[:-1])
            dt = np.r_[np.nan, np.diff(ts)]; dt[1:][~same_host] = np.nan
            df["dt_prev"] = dt
            sd = np.r_[False, df["dstaddr"].values[1:] == df["dstaddr"].values[:-1]]
            sd[1:][~same_host] = False
            df["same_dst_prev"] = sd.astype(np.float32)
            df["host_pos"] = df.groupby("srcaddr", sort=False).cumcount().values
            n_hosts = df["srcaddr"].nunique()
            df = df.drop(columns=["starttime", "dstaddr", "label"])
        else:
            df["pos"] = np.arange(len(df)) / max(len(df), 1)       # file order
            df = df.drop(columns=["label"]); n_hosts = None
        # sample target flows (windows still use the full host history)
        tgt = np.zeros(len(df), bool)
        for c in (0, 1):
            ii = np.where(df["y"].values == c)[0]
            tgt[rng.choice(ii, size=min(MAX_PER_SCEN_CLASS, len(ii)), replace=False)] = True
        df["target"] = tgt
        parts.append(df.reset_index(drop=True))
        report(f"  scenario {s:2d} {SCEN[s][0]:7s}: rows {n_all:>9,} -> labelled {len(df):>8,} "
               f"(normal {int((df.y == 0).sum()):,}, botnet {int((df.y == 1).sum()):,})"
               + (f", source hosts {n_hosts}" if n_hosts else "")
               + f" | targets {int(tgt.sum()):,} | {time.time() - t0:.0f}s")
    flows = pd.concat(parts, ignore_index=True)
    if mode == "host_seq":
        flows["srcaddr"] = flows["srcaddr"].astype("category")
    os.makedirs(CACHE_DIR, exist_ok=True); flows.to_pickle(cache)
    return flows, mode

# ----------------------------------------------------------------------------
# 2. Per-flow features. Categorical vocabularies are fitted on TRAINING rows only.
# ----------------------------------------------------------------------------
FLAGS = "SAFRPUEC"

class FlowEncoder:
    def __init__(self, mode, top_state=40, min_count=20):
        self.mode, self.top_state, self.min_count = mode, top_state, min_count

    def fit(self, df):
        vc = lambda c: df[c].value_counts()
        self.proto = [k for k, v in vc("proto").items() if v >= self.min_count]
        self.dir = [k for k, v in vc("dir").items() if v >= self.min_count]
        self.state = [k for k, v in vc("state").head(self.top_state).items() if v >= self.min_count]
        return self

    def transform(self, df):
        tp, tb, sb = (df[c].fillna(0).clip(lower=0).values.astype(np.float64)
                      for c in ["tot_pkts", "tot_bytes", "src_bytes"])
        dur = df["dur"].fillna(0).clip(lower=0).values
        db = np.clip(tb - sb, 0, None)
        cols = {"log_dur": np.log1p(dur), "log_tot_pkts": np.log1p(tp), "log_tot_bytes": np.log1p(tb),
                "log_src_bytes": np.log1p(sb), "log_dst_bytes": np.log1p(db),
                "log_bytes_per_pkt": np.log1p(tb / np.maximum(tp, 1)),
                "src_byte_ratio": sb / np.maximum(tb, 1),
                "log_pkt_rate": np.log1p(tp / (dur + 1e-3)), "log_byte_rate": np.log1p(tb / (dur + 1e-3)),
                "stos": df["stos"].fillna(-1).values, "dtos": df["dtos"].fillna(-1).values,
                "dtos_missing": df["dtos"].isna().values.astype(float)}
        if self.mode == "host_seq":
            dt = df["dt_prev"].values
            cols["log_dt_prev"] = np.where(np.isnan(dt), -1.0, np.log1p(np.clip(dt, 0, None)))
            cols["first_of_host"] = np.isnan(dt).astype(float)
            cols["same_dst_prev"] = df["same_dst_prev"].values
        is_tcp = (df["proto"].values == "tcp")
        st = df["state"].values.astype(str)
        parts = {"s": np.array([x.split("_", 1)[0] for x in st], dtype="U"),
                 "d": np.array([x.split("_", 1)[1] if "_" in x else "" for x in st], dtype="U")}
        for side, part in parts.items():
            for f in FLAGS:
                cols[f"tcp_{side}_{f}"] = (is_tcp & (np.char.find(part, f) >= 0)).astype(float)
        for name, vocab in [("proto", self.proto), ("dir", self.dir), ("state", self.state)]:
            v = df[name].values
            for k in vocab: cols[f"{name}={k}"] = (v == k).astype(float)
            cols[f"{name}=other"] = (~np.isin(v, vocab)).astype(float)
        self.names = list(cols)
        return np.column_stack([cols[k] for k in self.names]).astype(np.float32)


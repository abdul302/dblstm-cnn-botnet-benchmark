FEATS = ["Flow Duration", "Total Fwd Packets", "Total Length of Fwd Packets", "Fwd Packet Length Max",
         "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std", "Bwd Packet Length Max",
         "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std", "Flow Bytes/s",
         "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total",
         "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean",
         "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Fwd Header Length", "Bwd Header Length",
         "Fwd Packets/s", "Bwd Packets/s", "Min Packet Length", "Max Packet Length", "Packet Length Mean",
         "Packet Length Std", "Packet Length Variance", "FIN Flag Count", "PSH Flag Count", "ACK Flag Count",
         "Average Packet Size", "Subflow Fwd Bytes", "Init_Win_bytes_forward", "Init_Win_bytes_backward",
         "act_data_pkt_fwd", "min_seg_size_forward", "Active Mean", "Active Max", "Active Min", "Idle Mean",
         "Idle Max", "Idle Min"]                       # the cleaned-CSV features minus Destination Port
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

def family_of(label):
    l = str(label).strip()
    if l in ("BENIGN", "Normal Traffic"): return "Benign"
    if l in ("DDoS",): return "DDoS"
    if l.startswith("DoS"): return "DoS"
    if l in ("PortScan", "Port Scanning"): return "PortScan"
    if "Patator" in l or l == "Brute Force": return "BruteForce"
    if l.startswith("Web Attack") or l == "Web Attacks": return "WebAttack"
    if l in ("Bot", "Bots"): return "Bot"
    return None                                     # Infiltration, Heartbleed, unknown -> dropped

def has_ip_ts(path):
    try:
        cols = [c.strip() for c in pd.read_csv(path, nrows=0, encoding="latin1").columns]
    except Exception:
        return False
    return "Source IP" in cols and "Timestamp" in cols and "Label" in cols

def find_raw():
    out = []
    for root in [RAW_SEARCH_ROOT, RAW_DOWNLOAD_DIR]:
        for f in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
            if f not in out and has_ip_ts(f): out.append(f)
    return sorted(out)

def download_raw():
    import zipfile
    os.makedirs(RAW_DOWNLOAD_DIR, exist_ok=True)
    for url in RAW_ZIP_URLS:
        dst = os.path.join(RAW_DOWNLOAD_DIR, "raw.zip")
        try:
            print(f"  downloading {url}", flush=True); t0 = time.time()
            urllib.request.urlretrieve(url, dst + ".part"); os.replace(dst + ".part", dst)
            print(f"     {os.path.getsize(dst) / 1e6:.0f} MB in {time.time() - t0:.0f}s; extracting", flush=True)
            with zipfile.ZipFile(dst) as z: z.extractall(RAW_DOWNLOAD_DIR)
            os.remove(dst)
            return True
        except Exception as e:
            print(f"     FAILED: {e}")
    return False

FILE_ORDER = ["morning", "afternoon-portscan", "afternoon-ddos", "afternoon"]

def file_rank(path):
    b = os.path.basename(path).lower()
    day = next((i for i, d in enumerate(DAYS) if d.lower() in b), 9)
    part = next((i for i, k in enumerate(FILE_ORDER) if k in b), 0 if "morning" not in b else 0)
    if "afternoon" in b and "portscan" not in b and "ddos" not in b: part = 1
    if "portscan" in b: part = 2
    if "ddos" in b: part = 3
    if "morning" in b: part = 0
    return (day, part, b)

def find_ml():
    out = []
    for f in glob.glob(os.path.join(ML_DIR, "**", "*.csv"), recursive=True):
        try:
            cols = [c.strip() for c in pd.read_csv(f, nrows=0, encoding="latin1").columns]
        except Exception:
            continue
        if "Label" in cols and "Flow Duration" in cols: out.append(f)
    return sorted(out, key=file_rank)

def read_ml(path, offset):
    df = pd.read_csv(path, encoding="latin1", low_memory=False, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=["Label"])
    keep = [c for c in FEATS if c in df.columns]; miss = [c for c in FEATS if c not in df.columns]
    if miss: print(f"  WARNING {os.path.basename(path)} lacks {miss}")
    out = df[keep].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    for c in miss: out[c] = np.float32(0)
    out["fam"] = df["Label"].map(family_of).values
    out["day"] = next((d for d in DAYS if d.lower() in os.path.basename(path).lower()), "all")
    out["file_row"] = offset + np.arange(len(out))
    return out

def fix_time(ts):
    """CIC timestamps mix formats and some files use a 12-hour clock without AM/PM
    (e.g. 3:30 = 15:30). Capture hours were ~08:00-18:00, so hours < 8 get +12 h."""
    t = pd.to_datetime(ts.astype(str).str.strip(), dayfirst=True, format="mixed", errors="coerce")
    return t.where(t.dt.hour >= 8, t + pd.Timedelta(hours=12))

def read_raw(path):
    df = pd.read_csv(path, encoding="latin1", low_memory=False, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=["Label"])
    day = next((d for d in DAYS if d.lower() in os.path.basename(path).lower()), None)
    keep = [c for c in FEATS if c in df.columns]
    miss = [c for c in FEATS if c not in df.columns]
    if miss: print(f"  WARNING {os.path.basename(path)} lacks {miss}")
    out = df[keep].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    for c in miss: out[c] = np.float32(0)
    out["fam"] = df["Label"].map(family_of).values
    out["srcaddr"] = df["Source IP"].astype(str).str.strip().values
    out["dstaddr"] = df["Destination IP"].astype(str).str.strip().values
    out["ts"] = fix_time(df["Timestamp"]).values
    out["day"] = day or os.path.basename(path)
    out["file_row"] = np.arange(len(out))
    return out

def synthetic_data(mode, rng):
    parts = []
    for di, day in enumerate(DAYS):
        fams = {"Monday": [], "Tuesday": ["BruteForce"], "Wednesday": ["DoS"], "Thursday": ["WebAttack"],
                "Friday": ["Bot", "PortScan", "DDoS"]}[day]
        for h in range(8):
            fam = "Benign" if h >= len(fams) else fams[h]
            n = int(rng.integers(300, 700))
            t = pd.Timestamp(f"2017-07-0{3 + di} 09:00") + pd.to_timedelta(
                rng.exponential(0.3 if fam != "Benign" else 3, n).cumsum(), unit="s")
            X = rng.normal(0, 1, (n, len(FEATS))) + (0.0 if fam == "Benign" else 0.7 + 0.1 * CODE[fam])
            d = pd.DataFrame(np.abs(X * 100).astype(np.float32), columns=FEATS)
            d["fam"] = fam; d["srcaddr"] = f"192.168.{di}.{h}"
            d["dstaddr"] = [f"10.0.0.{k}" for k in rng.integers(0, 3 if fam != "Benign" else 40, n)]
            d["ts"] = t; d["day"] = day
            parts.append(d)
    df = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=1)
    df["file_row"] = np.arange(len(df))
    if mode == "flow": df = df.drop(columns=["srcaddr", "dstaddr", "ts"]); df["day"] = "all"
    return df

def load_flows():
    if not SMOKE_TEST:
        for m in (["host_seq", "flow"] if MODE == "auto" else [MODE]):
            hits = [h for root in [CACHE_DIR, CACHE_SEARCH_ROOT] for h in
                    sorted(glob.glob(os.path.join(root, "**", f"cicids_flows_{m}.pkl"), recursive=True))]
            if hits:
                print(f"Reusing flow cache {hits[0]} (no download needed)"); return pd.read_pickle(hits[0]), m
    mode = MODE
    raw = [] if SMOKE_TEST or MODE == "flow" else find_raw()
    if not SMOKE_TEST and mode in ("auto", "host_seq") and not raw:
        print("No original CSVs with Source IP + Timestamp found under /kaggle/input")
        if TRY_DOWNLOAD and download_raw(): raw = find_raw()
    if mode == "auto": mode = "host_seq" if (SMOKE_TEST or raw) else "flow"
    if mode == "host_seq" and not SMOKE_TEST and not raw:
        raise RuntimeError("MODE='host_seq' but no original CSVs were found. Add them or set MODE='flow'.")
    rng = np.random.default_rng(SEED)
    report(f"INPUT MODE: {mode}" + ("" if mode == "host_seq" else
           "  (no IP/timestamp -> no host sequences; features read as a sequence)"))
    if SMOKE_TEST:
        df = synthetic_data(mode, rng)
    elif mode == "host_seq":
        parts = []
        for f in raw:
            d = read_raw(f); parts.append(d)
            report(f"  {os.path.basename(f):60s} rows {len(d):>9,} | day {d['day'].iloc[0]} | "
                   f"bad timestamps {int(d['ts'].isna().sum()):,}")
        df = pd.concat(parts, ignore_index=True); del parts
        df = df.dropna(subset=["ts"])
    else:
        ml = find_ml()
        if ml:
            parts, off = [], 0
            for f in ml:
                d = read_ml(f, off); off += len(d); parts.append(d)
                report(f"  {os.path.basename(f):60s} rows {len(d):>9,} | day {d['day'].iloc[0]}")
            df = pd.concat(parts, ignore_index=True); del parts
            report("  source: per-day MachineLearningCVE CSVs (day known, no IP/timestamp)")
        else:
            df = pd.read_csv(CLEAN_CSV, low_memory=False)
            df.columns = [c.strip() for c in df.columns]
            fam = df["Attack Type"].map(family_of).values
            df = df[FEATS].astype(np.float32); df["fam"] = fam
            df["day"] = "all"; df["file_row"] = np.arange(len(df))
            report("  source: cleaned CSV (no day, no IP/timestamp)")
    n0 = len(df)
    dropped = df["fam"].isna().sum(); df = df[df["fam"].notna()].copy()
    X = df[FEATS].to_numpy(dtype=np.float32, copy=True)
    X[~np.isfinite(X)] = np.nan
    df[FEATS] = X
    df["scen"] = df["fam"].map(CODE).astype(int); df["y"] = (df["scen"] > 0).astype(int)
    report(f"rows {n0:,} | dropped (Infiltration/Heartbleed/unknown) {int(dropped):,} | kept {len(df):,}")
    if mode == "host_seq":
        df = df.sort_values(["day", "srcaddr", "ts", "file_row"], kind="mergesort").reset_index(drop=True)
        ts = df["ts"].values.astype("datetime64[us]").astype(np.int64) / 1e6
        key = (df["day"] + "|" + df["srcaddr"]).values
        same = key[1:] == key[:-1]
        dt = np.r_[np.nan, np.diff(ts)]; dt[1:][~same] = np.nan
        df["dt_prev"] = dt
        sd = np.r_[False, df["dstaddr"].values[1:] == df["dstaddr"].values[:-1]]; sd[1:][~same] = False
        df["same_dst_prev"] = sd.astype(np.float32)
        df["host_pos"] = df.groupby(key, sort=False).cumcount().values
        df["pos"] = df.groupby("day")["ts"].rank(method="first", pct=True).values
        df = df.drop(columns=["srcaddr", "dstaddr", "ts"])
    else:
        df = df.reset_index(drop=True)
        df["pos"] = df.groupby("day")["file_row"].rank(method="first", pct=True).values  # row order = time proxy
    # sample target flows (windows still use the full host history)
    tgt = np.zeros(len(df), bool)
    for (day, fam), g in df.groupby(["day", "fam"]):
        cap = MAX_BENIGN_PER_DAY * (5 if day == "all" else 1) if fam == "Benign" else MAX_PER_ATTACK
        if fam != "Benign":                       # attack cap is per family over all days
            cap = int(cap * len(g) / max((df["fam"] == fam).sum(), 1))
        ii = g.index.values
        tgt[rng.choice(ii, size=min(cap, len(ii)), replace=False)] = True
    df["target"] = tgt
    report(str(df.groupby(["day", "fam"])["target"].agg(["size", "sum"]).rename(
        columns={"size": "flows", "sum": "targets"})))
    os.makedirs(CACHE_DIR, exist_ok=True)
    df.to_pickle(os.path.join(CACHE_DIR, f"cicids_flows_{mode}{'_smoke' if SMOKE_TEST else ''}.pkl"))
    return df, mode

# ----------------------------------------------------------------------------
# 2. Per-flow features: fixed signed-log transform (no fitting); the scaler that
#    follows is fitted on training rows only.
# ----------------------------------------------------------------------------
class FlowEncoder:
    def __init__(self, mode): self.mode = mode
    def fit(self, df): return self
    def transform(self, df):
        X = df[FEATS].values.astype(np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        X = np.sign(X) * np.log1p(np.abs(X))
        cols = {f: X[:, j] for j, f in enumerate(FEATS)}
        cols["has_nan_or_inf"] = (~np.isfinite(df[FEATS].values)).any(1).astype(float)
        if self.mode == "host_seq":
            dt = df["dt_prev"].values
            cols["log_dt_prev"] = np.where(np.isnan(dt), -1.0, np.log1p(np.clip(dt, 0, None)))
            cols["first_of_host"] = np.isnan(dt).astype(float)
            cols["same_dst_prev"] = df["same_dst_prev"].values
        self.names = list(cols)
        return np.column_stack([cols[k] for k in self.names]).astype(np.float32)


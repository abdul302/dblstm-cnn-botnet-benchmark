
FAMCODE = {"benign": 0, "gafgyt": 1, "mirai": 2}
CONTEXT_COLS = []                                  # no host window in N-BaIoT
DESIGN_NAMES = {"A": "unseen device (leave-one-device-out)", "B": "unseen attack family",
                "B1_gafgyt_to_mirai": "unseen attack family: train Gafgyt, test Mirai",
                "B2_mirai_to_gafgyt": "unseen attack family: train Mirai, test Gafgyt"}
def GROUP_NAME(code): return f"D{code // 10}-{['benign', 'gafgyt', 'mirai'][code % 10]}"
LAYOUT = None

def load_raw():
    if SMOKE_TEST: return synthetic_data()
    hits = [CACHE] if os.path.exists(CACHE) else sorted(
        glob.glob(os.path.join(CACHE_SEARCH_ROOT, "**", "nbaiot*cache*.npz"), recursive=True))
    if hits:
        z = np.load(hits[0], allow_pickle=True); print(f"Loaded cached sample from {hits[0]}")
        return z["X"], pd.DataFrame(z["meta"].item()), list(z["cols"])
    rng = np.random.default_rng(SEED)
    files = sorted(glob.glob(os.path.join(DATA_DIR, "**", "*.csv"), recursive=True))
    pat = re.compile(r"^(\d)\.(benign|gafgyt|mirai)\.?(\w*)\.csv$")
    Xs, metas, cols = [], [], None
    for f in files:
        m = pat.match(os.path.basename(f))
        if not m: continue
        dev, fam, atk = int(m.group(1)), m.group(2), (m.group(3) or "benign")
        df = pd.read_csv(f, dtype=np.float32)
        if cols is None: cols = list(df.columns)
        df = df[cols]; n = len(df)
        cap = MAX_ROWS_PER_BENIGN_FILE if fam == "benign" else MAX_ROWS_PER_ATTACK_FILE
        keep = np.sort(rng.choice(n, size=min(cap, n), replace=False))         # time order kept
        Xs.append(df.values[keep]); del df
        metas.append(pd.DataFrame({"dev": dev, "fam": fam, "atk": atk, "pos": keep / n}))
        report(f"  {os.path.basename(f):28s} rows {n:>9,} -> kept {len(keep):>7,}")
    if not Xs: raise RuntimeError(f"no N-BaIoT CSVs like '1.benign.csv' under {DATA_DIR}")
    X = np.vstack(Xs).astype(np.float32); meta = pd.concat(metas, ignore_index=True)
    ok = np.isfinite(X).all(1); X, meta = X[ok], meta[ok].reset_index(drop=True)
    np.savez_compressed(CACHE, X=X, meta=np.array(meta.to_dict("list"), dtype=object), cols=np.array(cols))
    return X, meta, cols

def load_flows():
    global LAYOUT
    X, meta, cols = load_raw()
    LAYOUT, stats = window_layout(cols)
    flows = pd.DataFrame(X[:, LAYOUT.reshape(-1)],
                         columns=[f"{l}_{s}" for l in LAMBDAS for s in stats]).astype(np.float32)
    flows["dev"] = meta["dev"].values.astype(int); flows["fam"] = meta["fam"].values
    flows["atk"] = meta["atk"].values; flows["pos"] = meta["pos"].values
    flows["y"] = (flows["fam"] != "benign").astype(int)
    flows["scen"] = flows["dev"] * 10 + flows["fam"].map(FAMCODE).astype(int)
    flows["target"] = True
    report(str(pd.crosstab(flows["dev"], flows["fam"])))
    return flows, "decay"

class FlowEncoder:
    """Signed log of the 5 x 23 statistics (no fitting; scalers follow, fitted on training rows)."""
    def __init__(self, mode): self.mode = mode
    def fit(self, df): return self
    def transform(self, df):
        self.names = [c for c in df.columns if re.match(r"L(0\.01|0\.1|1|3|5)_", c)]
        X = np.nan_to_num(df[self.names].values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return (np.sign(X) * np.log1p(np.abs(X))).astype(np.float32)

def base_experiments(flows):
    dev, fam, atk, pos = flows["dev"].values, flows["fam"].values, flows["atk"].values, flows["pos"].values
    ben = fam == "benign"; base = []
    if RUN_A:
        devs = sorted(set(dev))
        for d in devs:
            v = devs[(devs.index(d) + 1) % len(devs)]
            tr = (dev != d) & (dev != v)
            base.append({"exp": f"A_dev{d}", "design": "A", "fit_rows": np.where(tr)[0], "train": np.where(tr)[0],
                         "val": np.where(dev == v)[0], "test": np.where(dev == d)[0],
                         "note": f"test device {d}, validation device {v}, train the other devices"})
    if RUN_B:
        b_tr, b_va, b_te = ben & (pos < SPLIT[0]), ben & (pos >= SPLIT[0]) & (pos < SPLIT[1]), ben & (pos >= SPLIT[1])
        mirai_devs = np.isin(dev, sorted(set(dev[fam == "mirai"])))
        for name, tr_f, te_f, val_atk, te_devs in [("B1_gafgyt_to_mirai", "gafgyt", "mirai", "udp", mirai_devs),
                                                    ("B2_mirai_to_gafgyt", "mirai", "gafgyt", "udpplain", np.ones_like(ben))]:
            tr_att = fam == tr_f
            tr = b_tr | (tr_att & (atk != val_atk))
            base.append({"exp": name, "design": "B", "fit_rows": np.where(tr)[0], "train": np.where(tr)[0],
                         "val": np.where(b_va | (tr_att & (atk == val_atk)))[0],
                         "test": np.where((b_te & te_devs) | (fam == te_f))[0],
                         "note": f"train {tr_f} (+ benign first {SPLIT[0]:.0%}), validate on {tr_f}.{val_atk}, test {te_f}"})
    return base

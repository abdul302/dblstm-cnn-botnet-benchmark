LAMBDAS = ["L0.01", "L0.1", "L1", "L3", "L5"]       # longest -> shortest window

def window_layout(cols):
    """Return an index array (5, 23) mapping columns to (window, statistic)."""
    stat_names, table = [], {}
    for j, c in enumerate(cols):
        m = re.search(r"_(L0\.01|L0\.1|L1|L3|L5)_", c)
        if not m:
            return fallback_layout(len(cols), c)
        lam = m.group(1)
        stat = c.replace(f"_{lam}_", "_")
        if stat not in stat_names: stat_names.append(stat)
        table[(lam, stat)] = j
    assert len(stat_names) == 23, f"expected 23 statistics, found {len(stat_names)}"
    return np.array([[table[(lam, s)] for s in stat_names] for lam in LAMBDAS]), stat_names

def fallback_layout(n, bad):
    """Original UCI column order: MI_dir(3 stats), H(3), HH(7), HH_jit(3), HpHp(7),
    each block listed for windows L5, L3, L1, L0.1, L0.01."""
    assert n == 115, f"expected 115 features, got {n}"
    print(f"NOTE: column '{bad}' has no window tag; using the original N-BaIoT column order.")
    idx, start, stats = np.zeros((5, 23), dtype=int), 0, 0
    for k in [3, 3, 7, 3, 7]:
        for w in range(5):                       # file order L5..L0.01 -> rows 4..0
            for j in range(k):
                idx[4 - w, stats + j] = start + w * k + j
        start += 5 * k; stats += k
    return idx, [f"stat{j}" for j in range(23)]

def synthetic_data():
    rng = np.random.default_rng(SEED)
    s3, s7 = ["weight", "mean", "variance"], ["weight", "mean", "std", "magnitude", "radius", "covariance", "pcc"]
    cols = [f"{g}_{l}_{s}" for g, st in [("MI_dir", s3), ("H", s3), ("HH", s7), ("HH_jit", s3), ("HpHp", s7)]
            for l in ["L5", "L3", "L1", "L0.1", "L0.01"] for s in st]       # original UCI order
    rows = []
    for d in range(1, 10):
        shift = rng.normal(0, 0.3, 115)
        for fam, atks in [("benign", ["benign"]), ("gafgyt", ["combo", "udp"]),
                          ("mirai", ["ack", "udpplain"] if d not in (3, 7) else [])]:
            for a in atks:
                n = 400
                base = rng.normal(0, 1, (n, 115)) + shift
                if fam != "benign": base += (1.0 if fam == "gafgyt" else 0.8)
                for i in range(n):
                    rows.append((base[i], d, fam, a, i / n))
    X = np.stack([r[0] for r in rows]).astype(np.float32) * 50
    meta = pd.DataFrame({"dev": [r[1] for r in rows], "fam": [r[2] for r in rows],
                         "atk": [r[3] for r in rows], "pos": [r[4] for r in rows]})
    return X, meta, cols

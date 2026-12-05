
SCEN = {0: ("Benign",), 1: ("DoS",), 2: ("DDoS",), 3: ("PortScan",), 4: ("BruteForce",), 5: ("WebAttack",), 6: ("Bot",)}
FAMILIES = ["DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot"]
CODE = {v[0]: k for k, v in SCEN.items()}
CONTEXT_COLS = ["log_dt_prev", "first_of_host", "same_dst_prev"]
DESIGN_NAMES = {"A": "unseen attack family", "B": "temporal split, all families seen"}
def GROUP_NAME(code): return SCEN[code][0]

def base_experiments(flows):
    fam, tgt = flows["fam"].values, flows["target"].values
    ben = fam == "Benign"
    pb = flows.groupby("day")["pos"].rank(method="first", pct=True).values
    base = []
    if RUN_A:
        b_tr, b_va = ben & (pb < BENIGN_SPLIT[0]), ben & (pb >= BENIGN_SPLIT[0]) & (pb < BENIGN_SPLIT[1])
        b_te = ben & (pb >= BENIGN_SPLIT[1])
        for i, f in enumerate(FAMILIES):
            v = FAMILIES[(i + 1) % len(FAMILIES)]
            tr_f = [x for x in FAMILIES if x not in (f, v)]
            fit = b_tr | np.isin(fam, tr_f)
            base.append({"exp": f"A_{f}", "design": "A", "fit_rows": np.where(fit)[0],
                         "train": np.where(fit & tgt)[0], "val": np.where((b_va | (fam == v)) & tgt)[0],
                         "test": np.where((b_te | (fam == f)) & tgt)[0],
                         "note": f"unseen test family {f}, val family {v}, train {tr_f} + benign"})
    if RUN_B:
        pc = flows.groupby(["day", "fam"])["pos"].rank(method="first", pct=True).values
        fit = pc < B_SPLIT[0]
        base.append({"exp": "B_temporal", "design": "B", "fit_rows": np.where(fit)[0],
                     "train": np.where(fit & tgt)[0],
                     "val": np.where((pc >= B_SPLIT[0]) & (pc < B_SPLIT[1]) & tgt)[0],
                     "test": np.where((pc >= B_SPLIT[1]) & tgt)[0],
                     "note": f"temporal: per day+family first {B_SPLIT[0]:.0%} train, next val, last {1 - B_SPLIT[1]:.0%} test"})
    return base


SCEN = {1: ("Neris", 42, "20110810"), 2: ("Neris", 43, "20110811"), 3: ("Rbot", 44, "20110812"),
        4: ("Rbot", 45, "20110815"), 5: ("Virut", 46, "20110815-2"), 6: ("Menti", 47, "20110816"),
        7: ("Sogou", 48, "20110816-2"), 8: ("Murlo", 49, "20110816-3"), 9: ("Neris", 50, "20110817"),
        10: ("Rbot", 51, "20110818"), 11: ("Rbot", 52, "20110818-2"), 12: ("NsisAy", 53, "20110819"),
        13: ("Virut", 54, "20110815-3")}
FAMILIES = ["Neris", "Rbot", "Virut", "Menti", "Sogou", "Murlo", "NsisAy"]
VAL_SKIP = ["Sogou"]
CONTEXT_COLS = ["log_dt_prev", "first_of_host", "same_dst_prev"]
DESIGN_NAMES = {"A": "unseen botnet family", "B": "official CTU-13 scenario split"}
def GROUP_NAME(code): return f"S{code}-{SCEN[code][0]}"

def base_experiments(flows):
    scen, tgt = flows["scen"].values, flows["target"].values
    base = []
    if RUN_A:
        cand = [f for f in FAMILIES if f not in VAL_SKIP]
        for i, f in enumerate(FAMILIES):
            v = next(FAMILIES[(i + d) % len(FAMILIES)] for d in range(1, len(FAMILIES))
                     if FAMILIES[(i + d) % len(FAMILIES)] in cand)
            te_s = [s for s in SCEN if SCEN[s][0] == f]; va_s = [s for s in SCEN if SCEN[s][0] == v]
            tr_s = [s for s in SCEN if s not in te_s + va_s]
            fit = np.isin(scen, tr_s)
            base.append({"exp": f"A_{f}", "design": "A", "fit_rows": np.where(fit)[0],
                         "train": np.where(fit & tgt)[0], "val": np.where(np.isin(scen, va_s) & tgt)[0],
                         "test": np.where(np.isin(scen, te_s) & tgt)[0],
                         "note": f"test {f} {te_s}, val {v} {va_s}, train {tr_s}"})
    if RUN_B:
        pc = flows.groupby(["scen", "y"])["pos"].rank(method="first", pct=True).values
        intr = np.isin(scen, B_TRAIN); cut = 1 - VAL_TAIL
        fit = intr & (pc <= cut)
        base.append({"exp": "B_official", "design": "B", "fit_rows": np.where(fit)[0],
                     "train": np.where(fit & tgt)[0], "val": np.where(intr & (pc > cut) & tgt)[0],
                     "test": np.where(np.isin(scen, B_TEST) & tgt)[0],
                     "note": f"train {B_TRAIN} (first {cut:.0%}), val last {VAL_TAIL:.0%} per class, test {B_TEST}"})
    return base

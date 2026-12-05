# Quick inspection of the CTU-13, CICIDS2017 and TII-SSRC-23 files on Kaggle.
# Run it in a cell (takes a few minutes) and send back the full output.
import glob, os
import pandas as pd

ROOT = "/kaggle/input"
KEYWORDS = ["ctu", "cic", "ids2017", "tii", "ssrc", "iot-23", "iot23"]

files = [f for f in glob.glob(os.path.join(ROOT, "**", "*.*"), recursive=True)
         if f.lower().endswith((".csv", ".parquet", ".binetflow", ".txt", ".labeled"))
         and any(k in f.lower() for k in KEYWORDS)]
print(f"{len(files)} candidate files\n")
for f in sorted(files):
    size = os.path.getsize(f) / 1e6
    print("=" * 90); print(f"{f}  ({size:.1f} MB)")
    try:
        head = pd.read_parquet(f).head(3) if f.endswith(".parquet") else pd.read_csv(f, nrows=3, low_memory=False)
    except Exception as e:
        print("   could not read:", e); continue
    print("   columns:", list(head.columns))
    print(head.to_string(max_colwidth=25))
    lab = [c for c in head.columns if any(k in c.lower() for k in ["label", "attack", "class", "scenario", "capture"])]
    for c in lab:
        try:
            s = (pd.read_parquet(f, columns=[c])[c] if f.endswith(".parquet")
                 else pd.read_csv(f, usecols=[c], low_memory=False)[c])
            vc = s.astype(str).value_counts()
            print(f"   [{c}] {len(s):,} rows, {len(vc)} distinct values. Top 25:")
            print(vc.head(25).to_string())
        except Exception as e:
            print(f"   [{c}] could not count: {e}")

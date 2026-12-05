import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..") + os.sep   # writes the 4 v5 scripts next to this folder
parts = {"cicids2017_v5.py": ["cic_head.py", "common_cfg.py", "cic_tail.py", "cic_loader.py", "core.py"],
         "ctu13_v5.py": ["ctu_head.py", "common_cfg.py", "ctu_tail.py", "ctu_loader.py", "core.py"],
         "nbaiot_v5.py": ["nb_head.py", "common_cfg.py", "nb_mid.py", "nb_tail.py", "core.py"],
         "iot23_v5.py": ["iot_head.py", "common_cfg.py", "iot_loader.py", "core.py"]}
out = (sys.argv[1].rstrip(os.sep) + os.sep) if len(sys.argv) > 1 else D
for name, fs in parts.items():
    txt = "\n".join(open(os.path.join(HERE, f)).read().rstrip() + "\n" for f in fs)
    txt += '\n\nif __name__ == "__main__":\n    main()\n'
    open(out + name, "w").write(txt)
    print(name, len(txt.splitlines()), "lines")

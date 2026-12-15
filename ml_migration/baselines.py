"""Classic bin-packing baselines vs. the other methods on test1-3 (480 scenarios)."""
import json, os
import pandas as pd
import msim as M, run as R
from evaluate import RES, boot
from consolidation import chosen
def main():
    cfgs = json.load(open(os.path.join(RES, "all_configs.json")))
    ms = []
    for k in ("first", "best", "worst"):
        ms.append((f"{k}-fit, no migration", dict(place=(f"nom-{k}", 1.0), trig="off")))
        ms.append((f"{k}-fit + threshold migration", dict(place=(f"nom-{k}", 1.0), trig="est", mest=("prev", 1.0))))
    ms += chosen(cfgs)
    cases = [c for sp in ("test1", "test2", "test3") for c in M.test_cases(sp)]
    df = R.run(ms, cases)
    s = R.summarize(df).set_index("method").loc[[m for m, _ in ms]]
    wide = df.pivot_table(index=["split", "case", "type"], columns="method", values="high")
    ref = "best-fit, no migration"
    out = []
    for k in s.index:
        d = (wide[k] - wide[ref]).to_numpy(); lo, hi = boot(d)
        out.append(f"{d.sum():+.0f} [{lo:+.0f},{hi:+.0f}]")
    s["vs_best_fit"] = out
    s.reset_index().to_csv(os.path.join(RES, "baselines_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()

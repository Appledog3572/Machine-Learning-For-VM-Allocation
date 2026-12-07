"""Classic bin-packing baselines vs. the other methods on test2+test3 (320 scenarios)."""
import json, os
import pandas as pd
import msim as M, run as R
from evaluate import RES, boot
def main():
    cfgs = json.load(open(os.path.join(RES, "all_configs.json")))
    ms = []
    for k in ("first", "best", "worst"):
        ms.append((f"{k}-fit, no migration", dict(place=(f"nom-{k}", 1.0), trig="off")))
        ms.append((f"{k}-fit + threshold migration", dict(place=(f"nom-{k}", 1.0), trig="est", mest=("prev", 1.0))))
    ms.append(("traditional load-prev + migration", cfgs["prevx1.0 | rule prev>0.85"]))
    ms.append(("C final: ML placement + host RF", cfgs["pkcx1.0 | hostRF tau=0.2"]))
    ms.append(("rule-only max12 + migration", cfgs["max12x1.0 | rule prev>0.85"]))
    ms.append(("rule placement + LightGBM migration", cfgs["rule-place | lgb22 tau=0.1 | min-RAM"]))
    cases = M.test_cases("test2") + M.test_cases("test3")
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

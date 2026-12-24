"""5000-VM extension: the whole study again with 5x more scenarios, on a copy of the team's pipeline.

Same protocol as TECHNICAL.md 18 (train = Azure days 0-2, val = day 3, test1/2/3 = days 4/5/6; selection on val only),
but the Azure pool is 5000 VMs (make_azure_subset.py --vms 5000) instead of 500 and every split is 5x larger:
train 250, val 60, test1-3 100 scenarios per type. Both the team's models (VM 1-hour peak GBDT, host classifier chosen by host_ml.py select) and the new
models are retrained on the new train split with their own scripts; training-row caps are scaled by 5.

Everything lives in work/big/ (mlp = copy of ml_prediction scripts + models, azure_subset, scenarios) and
results_big/. Each stage leaves work/big/done/<stage>; rerunning skips finished stages.
Usage: py -3.13 big.py            (logs in work/big/logs/)
"""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = sys.argv[1] if len(sys.argv) > 1 else "big"      # "smoke": tiny end-to-end test
BIG = os.path.join(HERE, "work", EXP)
GEN = os.path.join(HERE, "work", "big", "gen_univ")    # B generator seeds 100-169 (TECHNICAL.md 15.6)
MLP = os.path.join(BIG, "mlp")
# the 5000-VM pool is not in git; it sits in the main checkout, which may not be this worktree
GIT_DIR = subprocess.check_output(["git", "-C", HERE, "rev-parse", "--path-format=absolute", "--git-common-dir"], text=True).strip()
SRC5000 = os.path.join(os.path.dirname(GIT_DIR), "ml_experiments", "work", "azure_v2", "azure_subset_5000")
PY = sys.executable
N = ({"train": 4, "val": 2, "test1": 2, "test2": 2, "test3": 2} if EXP == "smoke" else
     {"train": 250, "val": 60, "test1": 100, "test2": 100, "test3": 100})
JOBS = int(os.environ.get("MSIM_JOBS", "14"))
ENV = dict(os.environ, MSIM_EXP=EXP, MSIM_JOBS=str(JOBS), MSIM_N=",".join(map(str, N.values())), PYTHONIOENCODING="utf-8")

C_TRAIN = """
import numpy as np, host_ml as H
orig = H.model_zoo
def zoo():
    z = orig()
    for m in z.values():
        if hasattr(m, "n_jobs"): m.n_jobs = int(H.os.environ.get("MSIM_JOBS", "14"))
    return z
H.model_zoo = zoo
tr = np.load(H.os.path.join(H.OUT, "host_ml_train.npz"))["data"]
nf = len(H.FEATS)
avail = min(int((tr[:, nf + 4] == i).sum()) for i in range(len(H.MT.TYPES)))
per = min(500_000, avail)
print("rows per type: available", avail, "used", per, flush=True)
del tr
H.train(per_type=per)
"""


JAVA_FILTER = """
import subprocess, sys
p = subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
ok = False
for raw in p.stdout:          # CloudSim logs are GBs: keep only the verdict lines
    line = raw.decode("utf-8", "replace")
    if "VERIFY" in line or "MISMATCH" in line:
        print(line.strip(), flush=True)
        if "VERIFY identical" in line:
            a, b = line.split("identical")[1].split("/")
            ok = int(a) == int(b)
sys.exit(0 if p.wait() == 0 and ok else 1)
"""


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(BIG, "logs", "big.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sh(stage, cmds, cwd=HERE):
    done = os.path.join(BIG, "done", stage)
    if os.path.exists(done):
        log(f"skip {stage} (done)")
        return
    log(f"start {stage}")
    t0 = time.time()
    with open(os.path.join(BIG, "logs", stage + ".log"), "a", encoding="utf-8") as out:
        for c in cmds:
            out.write(f"\n$ {' '.join(c)}\n"); out.flush()
            r = subprocess.run(c, cwd=cwd, env=ENV, stdout=out, stderr=subprocess.STDOUT)
            if r.returncode:
                log(f"FAILED {stage}: {' '.join(c)} (exit {r.returncode})")
                sys.exit(1)
    open(done, "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"done {stage} in {(time.time() - t0) / 60:.1f} min")


def verify_cfgs():
    res = os.path.join(HERE, "results_" + EXP)
    import pandas as pd
    s = pd.read_csv(os.path.join(res, "test_summary.csv"))
    cfgs = json.load(open(os.path.join(res, "all_configs.json")))
    out = {r.method: cfgs[r.config] for r in s.itertuples() if r.method != "best of team models, knobs retuned"}
    for k, v in json.load(open(os.path.join(res, "consolidation_configs.json"))).items():
        strat, cons = k.split(" | cons ")
        if cons == "0.2" or (cons == "off" and "fit" in strat):
            out[k] = v
    sys.path.insert(0, HERE)
    import oracle
    out["oracle fut12 placement + oracle migration"] = oracle.CFGS["oracle fut12 placement + oracle migration"]
    p = os.path.join(BIG, "verify.json")
    json.dump(out, open(p, "w"), indent=0)
    return p


def main():
    for d in ("logs", "done", "work", "models"):
        os.makedirs(os.path.join(BIG, d), exist_ok=True)
    log(f"=== big.py {EXP} start")
    if not os.path.exists(os.path.join(MLP, "host_ml.py")):      # copy of the team scripts and models
        src = os.path.join(os.path.dirname(HERE), "ml_prediction")
        os.makedirs(MLP, exist_ok=True)
        for f in os.listdir(src):
            if f.endswith(".py") or f == "b_azure_ids.txt":
                shutil.copy(os.path.join(src, f), MLP)
        shutil.copytree(os.path.join(src, "models"), os.path.join(MLP, "models"), dirs_exist_ok=True)
    bdir = os.path.join(BIG, "B_VM測資")       # make_type_scenarios.py loads ../B_VM測資/generate.py
    if not os.path.exists(bdir):
        shutil.copytree(os.path.join(os.path.dirname(HERE), "B_VM測資"), bdir)
    az = os.path.join(MLP, "azure_subset")
    if not os.path.exists(os.path.join(az, "cpu_readings.csv")):
        log("copy azure_subset_5000 -> work/big/mlp/azure_subset")
        os.makedirs(az, exist_ok=True)
        for f in ("vms.csv", "cpu_readings.csv"):
            shutil.copy(os.path.join(SRC5000, f), os.path.join(az, f))
    types = os.path.join("placement_study", "types")
    sh("scenarios", [[PY, "make_type_scenarios.py", "--split", sp, "--n", str(n), "--out", types] for sp, n in N.items()],
       cwd=MLP)
    sh("c_vm_model", [[PY, "train_peak_clean.py", "--gen", GEN, "--azure", "azure_subset"]],
       cwd=MLP)
    sh("preds", [[PY, "prep_scenarios.py", "preds"]])
    sh("c_host_model", [[PY, "host_ml.py", "collect", "--split", "train", "--n", str(N["train"]), "--jobs", str(JOBS)],
                        [PY, "host_ml.py", "collect", "--split", "val", "--n", str(N["val"]), "--jobs", str(JOBS)],
                        [PY, "-c", C_TRAIN],
                        [PY, "host_ml.py", "select", "--n", str(N["val"]), "--jobs", str(JOBS)]], cwd=MLP)
    sh("new_collect", [[PY, "hostmodels.py", "collect"]])
    sh("new_train", [[PY, "hostmodels.py", "train"]])
    sh("new_dagger", [[PY, "hostmodels.py", "dagger", "lgb", "0.1"]])
    sh("new_vm", [[PY, "hostmodels.py", "vm"]])
    sh("grid", [[PY, "grid.py"]])
    sh("search", [[PY, "evaluate.py", "search"]])
    sh("report", [[PY, "evaluate.py", "report"]])
    sh("baselines", [[PY, "baselines.py"]])
    sh("consolidation", [[PY, "consolidation.py"]])
    sh("oracle", [[PY, "oracle.py"]])
    if not os.path.exists(os.path.join(BIG, "done", "verify")):
        p = verify_cfgs()
        jv = os.path.join("work", "jv", "classes") + ";" + os.path.join("..", "sim_migration", "target", "dependency", "*")
        sh("verify", [[PY, "verify_cloudsim.py", p],
                      [PY, "-c", JAVA_FILTER, "java", "-cp", jv, "vmalloc.VerifyMain",
                       os.path.join("work", EXP, "work", "verify", "jobs.tsv")]])
    sh("plots", [[PY, "plot_summary.py"], [PY, "plot_consolidation.py"], [PY, "plot_by_workload.py"]])
    log("=== big.py finished")


if __name__ == "__main__":
    main()

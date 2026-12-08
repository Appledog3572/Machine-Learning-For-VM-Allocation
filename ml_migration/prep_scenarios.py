"""Rebuild the team's train / val scenarios exactly as TECHNICAL.md 18.6 describes.

  subset  ml_prediction/azure_subset = the first 500 VMs of a make_azure_subset.py --vms 5000 run (same seed 42,
          same filter and shuffle, so these are the 500 VMs of the default run)
  check   regenerate test1 into work/test1_check and compare with sim_migration/testdata (must be identical)
  make    make_type_scenarios.py --split train --n 50 / --split val --n 12  (default output placement_study/types)
  preds   write pred_pkc100.csv (team VM peak model, x1) into every train / val scenario, as
          cloudsim_migration_ref.py does for test1-3
Usage: python prep_scenarios.py subset <azure_subset_5000 dir> | check | make | preds
"""
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import msim as M

MLP = M.MLP
PY = sys.executable


def subset(src):
    dst = os.path.join(MLP, "azure_subset")
    os.makedirs(dst, exist_ok=True)
    v = pd.read_csv(os.path.join(src, "vms.csv"))
    v[v.vm_id < 500].to_csv(os.path.join(dst, "vms.csv"), index=False)
    n = 0
    with open(os.path.join(src, "cpu_readings.csv"), newline="") as f, \
            open(os.path.join(dst, "cpu_readings.csv"), "w", newline="") as g:
        g.write(f.readline())
        for line in f:
            if int(line.split(",", 1)[0]) < 500:
                g.write(line); n += 1
    print("azure_subset: 500 VMs,", n, "readings")


def gen(split, n, out):
    subprocess.run([PY, "make_type_scenarios.py", "--split", split, "--n", str(n), "--out", out], cwd=MLP, check=True)


def check():
    out = os.path.join(M.HERE, "work", "test1_check")
    gen("test1", 20, out)
    same = diff = 0
    for _, t, folder in M.test_cases("test1"):
        mine = os.path.join(out, "test1", t, os.path.basename(folder))
        for f in ("hosts.csv", "vms.csv", "workload.csv"):
            rd = lambda p: open(p, "rb").read().replace(b"\r\n", b"\n")    # git may check testdata out with CRLF
            if rd(os.path.join(mine, f)) == rd(os.path.join(folder, f)):
                same += 1
            else:
                diff += 1; print("DIFF", t, os.path.basename(folder), f)
    print(f"test1 regenerated vs sim_migration/testdata: identical {same}, different {diff}")


def _pred(folder):
    import host_ml as HM
    ctx = HM.Ctx(folder, need=("pkc",))
    rows = [f"{v.vm_id},{s},{repr(float(ctx.P['pkc'][(v.vm_id, s)]))}"
            for v in ctx.vms.itertuples() for s in range(int(v.start_slot), int(v.end_slot))]
    with open(os.path.join(folder, "pred_pkc100.csv"), "w", newline="\n") as f:
        f.write("vm_id,target_time_slot,predicted_cpu_mips\n" + "\n".join(rows) + "\n")
    return len(rows)


def preds():
    splits = ("train", "val", "test1", "test2", "test3") if M.EXP else ("train", "val")
    folders = [c[2] for sp in splits for c in M.test_cases(sp)]
    with ProcessPoolExecutor(M.JOBS) as ex:
        print(sum(ex.map(_pred, folders, chunksize=4)), "prediction rows in", len(folders), "scenarios")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "subset":
        subset(sys.argv[2])
    elif what == "check":
        check()
    elif what == "make":
        gen("train", M.N_SPLIT["train"], M.TYPES_DIR); gen("val", M.N_SPLIT["val"], M.TYPES_DIR)
    elif what == "preds":
        preds()

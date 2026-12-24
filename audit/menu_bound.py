"""Upper bounds on optional search cost savings, in bytes, with common mode tags."""
import csv
from pathlib import Path
root = Path(__file__).resolve().parents[1] / "real"

def rows(path):
    with (root / path).open(encoding="utf-8-sig", newline="") as fp:
        yield from csv.DictReader(fp)

def key(r):
    return r["dataset"], int(r["subject"]), int(r["block"])

def sensors():
    f = {key(r): int(r["total_bytes"]) for r in rows("r12/results/flac_per_block.csv")
         if r["encoder"] == "sf_max_L8" and int(r["header_bytes"]) == 86}
    choices = {k: {} for k in f}
    for r in rows("r12/results/rice_per_block.csv"):
        if r["interval"] == "32":
            choices[key(r)][r["cand_set"]] = min(int(r[c]) for c in
                ["r02_post_fb_bytes", "rice_r02path_warm_post_fb_bytes"])
    assert len(f) == 558
    for k, m in choices.items():
        yield k, m["binary"], m["expanded"], f[k]

def power():
    path = "r13/results/"
    h, r, z = [rows(path + name + ".csv") for name in
               ["factorial_per_block_wide", "rice256_per_block_wide", "baselines_per_block"]]
    for i, (a, b, c) in enumerate(zip(h, r, z, strict=True)):
        assert all(int(t["block_idx"]) == i for t in (a,b,c))
        local, expanded = [min(int(t[s+"_32_post_bytes"]) for t in (a,b)) for s in ("bin","exp")]
        yield ("power", 1, i), local, expanded, int(c["raw_zstd3_bytes"])

def report(data):
    print("data,external_discount,blocks,optional_before,with_external,optional_saved,wins,subjects_winning,largest_block_gain")
    for ds,n in [("ECG",96),("chest",462),("power",462)]:
        subset = [(k[1],a,b,c) for k,a,b,c in data if k[0] == ds]
        assert len(subset) == n
        for discount in ([0,44,86] if ds != "power" else [0]):
            gains = [(s,max(0,min(a,c-discount)-b)) for s,a,b,c in subset]
            print(ds,discount,n,sum(max(0,a-b) for _,a,b,c in subset),
                  sum(1+min(a,c-discount) for _,a,b,c in subset),sum(v for _,v in gains),
                  sum(v>0 for _,v in gains),len({s for s,v in gains if v}),max(v for _,v in gains),sep=",")

if __name__ == "__main__":
    report([*sensors(), *power()])

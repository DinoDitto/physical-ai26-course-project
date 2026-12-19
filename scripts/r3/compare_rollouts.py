"""逐集比較兩個（或更多）rollout jsonl（同 seed → 同物體位置）。
用法: python3 scripts/r3/compare_rollouts.py A.jsonl B.jsonl [C.jsonl ...]"""
import json, sys
from math import comb
def load(p):
    return {d["episode"]: d for d in map(json.loads, open(p)) if d["type"] == "episode"}
paths = sys.argv[1:]; runs = [load(p) for p in paths]
ks = sorted(runs[0])
assert all(r[k]["factors"]["object_position"] == runs[0][k]["factors"]["object_position"] for r in runs for k in ks), "物體位置不同"
ok = lambda r, k: r[k]["status"] == "succeeded"
for p, r in zip(paths, runs): print(f"{p}: {sum(ok(r,k) for k in ks)}/{len(ks)}")
groups = {"藍杯 x<8.85": lambda o: o["blue_cup"][0] < 8.85, "粉杯 y<6.43": lambda o: o["pink_cup"][1] < 6.43,
          "藍杯 x<8.85 且 y>=6.53": lambda o: o["blue_cup"][0] < 8.85 and o["blue_cup"][1] >= 6.53}
groups["其他（非 r3a 目標區）"] = lambda o: not (o["blue_cup"][0] < 8.85 or o["pink_cup"][1] < 6.43)
for n, f in groups.items():
    sub = [k for k in ks if f(runs[0][k]["factors"]["object_position"])]
    print(f"{n} (n={len(sub)}): " + " / ".join(str(sum(ok(r, k) for k in sub)) for r in runs))
for i in range(len(runs)):
    for j in range(i + 1, len(runs)):
        b = sum(ok(runs[i], k) and not ok(runs[j], k) for k in ks); c = sum(ok(runs[j], k) and not ok(runs[i], k) for k in ks)
        n = b + c; p = min(1, 2 * sum(comb(n, x) for x in range(0, min(b, c) + 1)) / 2 ** n) if n else 1
        print(f"[{i}] vs [{j}]: 只有[{i}]成功 {b}、只有[{j}]成功 {c}，McNemar 精確 p={p:.3f}")

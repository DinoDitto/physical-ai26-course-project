"""Cup Stacking 每格集數（照 my_specs/cup_stacking/object_pose.ttl：4x4 格，每格 >= 2 集）。
用法：python scripts/r3/cup_cells.py <dataset 目錄> [<dataset 目錄> ...]（多個就合併計算）"""
import sys, glob
import numpy as np, pandas as pd
AREA = {"blue_cup": (8.8, 9.0, 6.38, 6.58), "pink_cup": (9.0, 9.2, 6.38, 6.58)}
N = 4
def cells(dirs):
    firsts = []
    for d in dirs:
        df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{d}/data/*/*.parquet")))
        firsts.append(df.sort_values("index").groupby("episode_index").first())
    first = pd.concat(firsts)
    out = {}
    for obj, (x0, x1, y0, y1) in AREA.items():
        p = np.stack(first[f"object_position.{obj}"].values)
        c = np.zeros((N, N), int)  # c[iy, ix]
        for x, y in p[:, :2]:
            if x0 <= x <= x1 and y0 <= y <= y1:
                ix = min(int((x - x0) / (x1 - x0) * N), N - 1); iy = min(int((y - y0) / (y1 - y0) * N), N - 1)
                c[iy, ix] += 1
        out[obj] = c
    return len(first), out
if __name__ == "__main__":
    n, out = cells(sys.argv[1:])
    print(f"集數 {n}")
    for obj, c in out.items():
        x0, x1, y0, y1 = AREA[obj]; w = (x1 - x0) / N; h = (y1 - y0) / N
        print(f"\n{obj}（列 = y 由大到小，欄 = x 由小到大）")
        for iy in reversed(range(N)):
            print(f"  y {y0+iy*h:.3f}~{y0+(iy+1)*h:.3f}: " + " ".join(f"{v:2d}" for v in c[iy]))
        low = [(ix, iy) for iy in range(N) for ix in range(N) if c[iy, ix] < 2]
        print(f"  不足 2 集: {len(low)} 格，缺 {sum(2 - c[iy, ix] for ix, iy in low)} 集")
        for ix, iy in low:
            print(f"    x {x0+ix*w:.3f}~{x0+(ix+1)*w:.3f}, y {y0+iy*h:.3f}~{y0+(iy+1)*h:.3f}: {c[iy, ix]} 集")

"""r3 報告圖（M7）。輸出到 my_notes/figures/r3/。
用法: .venv/bin/python scripts/r3/make_r3_figures.py [對照組 rollout jsonl] [第 2 輪 rollout jsonl]"""
import collections, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK TC", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.labelcolor": "#191919", "text.color": "#191919"})
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # 預設調色盤 slot 1~5，固定順序
OUT = "my_notes/figures/r3"; os.makedirs(OUT, exist_ok=True)

runs = [("r1r2（50 集）", "outputs/rollout/20261218-203616.jsonl"),
        ("r1r2r3a（88 集）", "outputs/rollout/20261219-080833.jsonl"),
        ("r1r2r3ab（118 集，含 HG-DAgger）", "outputs/rollout/20261219-114600.jsonl")]
if len(sys.argv) > 1:
    runs.append(("r1r2r3ac2（同幀數對照，125 集）", sys.argv[1]))
if len(sys.argv) > 2:
    runs.append(("r1r2r3abb2（HG-DAgger 第 2 輪，148 集）", sys.argv[2]))
load = lambda p: {d["episode"]: d for d in map(json.loads, open(p)) if d["type"] == "episode"}
R = [(n, load(p)) for n, p in runs]
ks = sorted(R[0][1])
groups = [("全部", lambda o: True), ("藍杯 x<8.85", lambda o: o["blue_cup"][0] < 8.85),
          ("粉杯 y<6.43", lambda o: o["pink_cup"][1] < 6.43),
          ("其他區域", lambda o: not (o["blue_cup"][0] < 8.85 or o["pink_cup"][1] < 6.43))]

# 圖 1：各區域成功率（分組長條）
fig, ax = plt.subplots(figsize=(10, 5.6))
w = 0.8 / len(R)
for gi, (gname, f) in enumerate(groups):
    sub = [k for k in ks if f(R[0][1][k]["factors"]["object_position"])]
    for ri, (rname, r) in enumerate(R):
        s = sum(r[k]["status"] == "succeeded" for k in sub); rate = 100 * s / len(sub)
        x = gi + (ri - (len(R) - 1) / 2) * w
        ax.bar(x, rate, w - 0.02, color=SLOTS[ri], label=rname if gi == 0 else None, edgecolor="white", linewidth=2)
        ax.text(x, rate + 1.5, f"{s}/{len(sub)}", ha="center", va="bottom", fontsize=8, color="#666666")
ax.set_xticks(range(len(groups)), [g for g, _ in groups])
ax.set_ylabel("rollout 成功率（%）"); ax.set_ylim(0, 110)
ax.yaxis.grid(True, color="#e5e5e5"); ax.set_axisbelow(True)
ax.set_title("Cup Stacking：同一組 50 個測試場景（eval 檔、seed 42）", loc="left", fontsize=12)
ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
fig.tight_layout(); fig.savefig(f"{OUT}/success_by_region.png", dpi=150); plt.close(fig)

# 圖 2：HG-DAgger 介入 → 專家接手結果（依閘門原因、夾爪狀態）
H = [json.loads(l) for l in open("outputs/hgdagger/cup-stacking-r3b-hgdagger-it1.jsonl")]
c = collections.defaultdict(lambda: [0, 0])
for d in H:
    if d["gated"]:
        key = f'{d["gate_reason"]}，夾爪{"關" if d["expert_steps"] == 640 else "開"}'
        c[key][0 if d["outcome"] == "expert_success" else 1] += 1
keys = sorted(c, key=lambda k: -sum(c[k]))
fig, ax = plt.subplots(figsize=(8, 3.2))
ys = range(len(keys))[::-1]
succ = [c[k][0] for k in keys]; fail = [c[k][1] for k in keys]
ax.barh(list(ys), succ, color=SLOTS[0], label="專家成功（存下）", edgecolor="white", linewidth=2)
ax.barh(list(ys), fail, left=succ, color=SLOTS[1], label="專家失敗（丟棄）", edgecolor="white", linewidth=2)
for y, s, f in zip(ys, succ, fail):
    ax.text(s + f + 0.5, y, f"{s}/{s+f}", va="center", fontsize=9, color="#666666")
ax.set_yticks(list(ys), keys); ax.set_xlabel("介入次數")
ax.xaxis.grid(True, color="#e5e5e5"); ax.set_axisbelow(True)
ax.set_title("HG-DAgger 第 1 輪：66 次介入（全部在 S0）與專家接手結果", loc="left", fontsize=12)
ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/gate_takeovers.png", dpi=150); plt.close(fig)

# 圖 3：116 次嘗試的結果分佈（單一系列）
names = {"policy_success": "新手自己成功", "expert_success": "介入 → 專家成功", "expert_fail": "介入 → 專家失敗", "abort": "abort（杯子倒）"}
oc = collections.Counter(d["outcome"] for d in H)
order = ["policy_success", "expert_success", "expert_fail", "abort"]
fig, ax = plt.subplots(figsize=(7, 2.8))
ys = list(range(len(order)))[::-1]
ax.barh(ys, [oc[o] for o in order], color=SLOTS[0], edgecolor="white", linewidth=2)
for y, o in zip(ys, order):
    ax.text(oc[o] + 0.5, y, str(oc[o]), va="center", fontsize=9, color="#666666")
ax.set_yticks(ys, [names[o] for o in order]); ax.set_xlabel("次數")
ax.xaxis.grid(True, color="#e5e5e5"); ax.set_axisbelow(True)
ax.set_title(f"HG-DAgger 第 1 輪：{len(H)} 次嘗試的結果", loc="left", fontsize=12)
fig.tight_layout(); fig.savefig(f"{OUT}/attempt_outcomes.png", dpi=150); plt.close(fig)
print("written:", os.listdir(OUT))

# 圖 4：第 1 輪 vs 第 2 輪 嘗試結果比例（100% 堆疊橫條）
p2 = "outputs/hgdagger/cup-stacking-r3b-hgdagger-it2.jsonl"
if os.path.exists(p2):
    rounds = [("第 1 輪\n新手 r1r2r3a（34%）", H), ("第 2 輪\n新手 r1r2r3ab（82%）", [json.loads(l) for l in open(p2)])]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for yi, (rn, rows) in enumerate(rounds):
        cnt = collections.Counter(d["outcome"] for d in rows); left = 0
        for oi, o in enumerate(order):
            w_ = 100 * cnt[o] / len(rows)
            ax.barh(1 - yi, w_, left=left, color=SLOTS[oi], edgecolor="white", linewidth=2,
                    label=names[o] if yi == 0 else None)
            if w_ >= 6:
                ax.text(left + w_ / 2, 1 - yi, f"{cnt[o]}", ha="center", va="center", fontsize=9, color="white")
            left += w_
        ax.text(101, 1 - yi, f"共 {len(rows)} 次", va="center", fontsize=9, color="#666666")
    ax.set_yticks([1, 0], [r for r, _ in rounds]); ax.set_xlim(0, 112); ax.set_xlabel("佔全部嘗試的比例（%）")
    ax.set_title("HG-DAgger 兩輪收集：新手變強後，需要專家接手的比例下降", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=4)
    fig.tight_layout(); fig.savefig(f"{OUT}/rounds_comparison.png", dpi=150); plt.close(fig)
    print("written: rounds_comparison.png")

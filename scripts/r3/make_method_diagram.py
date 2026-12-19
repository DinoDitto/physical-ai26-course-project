"""報告用：自動閘門 HG-DAgger 流程圖 → my_notes/figures/r3/method_flow.png
用法: .venv/bin/python scripts/r3/make_method_diagram.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK TC", "font.size": 11})
INK, MUTED, LINE = "#191919", "#666666", "#9c9c9c"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

fig, ax = plt.subplots(figsize=(12, 5.6))
ax.set_xlim(0, 12); ax.set_ylim(0, 5.6); ax.axis("off")


def box(x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=color, lw=2))
    ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top", fontsize=12, color=INK, weight="bold")
    ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=9.5, color=MUTED, linespacing=1.5)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.6))


W, H = 3.0, 1.55
X = [0.2, 4.5, 8.8]; YT, YB = 3.2, 0.5
box(X[0], YT, W, H, "新手 policy", "目前最好的 ACT 模型\n自己執行任務（不存資料）", BLUE)
box(X[1], YT, W, H, "自動閘門", "每一步檢查：stall 卡住、drop 掉杯\ndiverge 越走越遠、time 時間不夠", ORANGE)
box(X[2], YT, W, H, "專家接手", "state machine 從當下的姿勢\n接著完成任務", AQUA)
box(X[2], YB, W, H, "只存接手後的片段", "專家成功才存（eval 的成功條件）\n新手的部分丟掉", AQUA)
box(X[1], YB, W, H, "合併資料、重新訓練", "舊資料 + 新片段\n同樣的 ACT 設定（100k 步）", BLUE)
box(X[0], YB, W, H, "評估", "eval 檔、seed 42\n同一組 50 個場景、逐集比較", MUTED)
ym, yb = YT + H / 2, YB + H / 2
arrow(X[0] + W, ym, X[1], ym)
arrow(X[1] + W, ym, X[2], ym); ax.text((X[1] + W + X[2]) / 2, ym + 0.12, "觸發", ha="center", va="bottom", fontsize=9.5, color=INK)
arrow(X[2] + W / 2, YT, X[2] + W / 2, YB + H); ax.text(X[2] + W / 2 + 0.12, (YT + YB + H) / 2, "專家成功", ha="left", va="center", fontsize=9.5, color=INK)
arrow(X[2], yb, X[1] + W, yb)
arrow(X[1], yb, X[0] + W, yb)
arrow(X[0] + W / 2, YB + H, X[0] + W / 2, YT); ax.text(X[0] + W / 2 + 0.12, (YT + YB + H) / 2, "新模型當下一輪的新手", ha="left", va="center", fontsize=9.5, color=INK)
ax.text(X[1] + W / 2, YT + H + 0.15, "沒觸發 → 新手繼續；新手自己成功或杯子倒（abort）→ 這次不存", ha="center", va="bottom", fontsize=9.5, color=MUTED)
ax.text(X[2] + W / 2 - 0.12, (YT + YB + H) / 2, "專家失敗 → 不存", ha="right", va="center", fontsize=9.5, color=MUTED)
ax.text(6.0, 5.45, "自動閘門 HG-DAgger：用規則代替人判斷何時介入、用 state machine 代替人當專家",
        ha="center", va="top", fontsize=13, color=INK)
fig.tight_layout(); fig.savefig("my_notes/figures/r3/method_flow.png", dpi=150); plt.close(fig)
print("written: my_notes/figures/r3/method_flow.png")

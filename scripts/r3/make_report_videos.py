"""把 scripts/r3/film_report_videos.sh 存的影格合成報告用的 mp4 與關鍵影格圖。
輸出：my_notes/videos/r3/*.mp4、my_notes/figures/r3/takeover_keyframes_<id>.png
用法: .venv/bin/python scripts/r3/make_report_videos.py [--only takeover|keyframes|eval ...]"""
import argparse, glob, json, os, re, shutil, subprocess
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
f_big, f_small = ImageFont.truetype(FONT, 26, index=3), ImageFont.truetype(FONT, 20, index=3)  # index 3 = TC
VID, FIG, TMP = "my_notes/videos/r3", "my_notes/figures/r3", "outputs/hgdagger/_video_tmp"
os.makedirs(VID, exist_ok=True)
FPS = 30
CROP = (130, 100, 430, 340)  # 前方相機裡手臂和杯子的區域（300x240），放大 2 倍
ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*", default=["takeover", "keyframes", "eval"])
ONLY = set(ap.parse_args().only)


def zoom(img):
    return img.crop(CROP).resize((600, 480), Image.LANCZOS)
COL = {"policy": (37, 125, 224), "gate": (244, 114, 48), "expert": (0, 184, 148), "ok": (0, 138, 23), "bad": (220, 60, 61)}
ZH = {"policy_success": "成功", "policy_fail": "失敗（時間到）", "abort": "失敗（杯子倒）",
      "expert_success": "專家成功", "expert_fail": "專家失敗"}


def caption(img, text, color, sub=""):
    w, h = img.size
    out = Image.new("RGB", (w, h + 70), "white")
    out.paste(img, (0, 70))
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, 12, 70], fill=color)
    d.text((24, 6), text, font=f_big, fill=(25, 25, 25))
    if sub:
        d.text((24, 40), sub, font=f_small, fill=(102, 102, 102))
    return out


def encode(frames_dir, out):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{frames_dir}/%05d.png",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out], check=True)
    print("written:", out)


def step_of(p):
    return int(re.findall(r"_(\d{4})", os.path.basename(p))[0])


# 1) 接手示範
rows = {r["attempt"]: r for r in map(json.loads, open("outputs/hgdagger/video-takeover.jsonl"))}
for aid, r in rows.items():
    fdir = f"outputs/hgdagger/video-takeover_frames/{aid:04d}"
    files = sorted(glob.glob(f"{fdir}/*.png"))
    if not files:
        continue
    tmp = f"{TMP}/takeover_{aid}"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    n, key = 0, [f for f in files if os.path.basename(f).startswith("b_")]
    sub = f"場景：第 1 輪 attempt {aid}（seed 1000）  結果：{ZH.get(r['outcome'], r['outcome'])}"
    for f in (files if "takeover" in ONLY else []):
        b = os.path.basename(f)
        img = Image.open(f).convert("RGB")
        if b.startswith("a_"):
            im = caption(img, f"新手 policy（cup-act-r1r2r3a）執行中　第 {step_of(f)} 步", COL["policy"], sub)
            reps = 1
        elif b.startswith("b_"):
            reason = b.rsplit("_", 1)[1][:-4]
            im = caption(img, f"閘門觸發：{reason}（第 {step_of(f)} 步）→ 專家接手", COL["gate"], sub)
            reps = FPS * 2  # 停 2 秒
        else:
            im = caption(img, f"專家 state machine 接手　第 {step_of(f)} 步", COL["expert"], sub)
            reps = 1
        for _ in range(reps):
            im.save(f"{tmp}/{n:05d}.png"); n += 1
    if "takeover" not in ONLY:
        n = None
    # 結尾停 2 秒
    last = caption(Image.open(files[-1]).convert("RGB"), f"結束：{ZH.get(r['outcome'], r['outcome'])}",
                   COL["ok"] if r["outcome"] == "expert_success" else COL["bad"], sub)
    if n is not None:
        for _ in range(FPS * 2):
            last.save(f"{tmp}/{n:05d}.png"); n += 1
        encode(tmp, f"{VID}/takeover_attempt{aid}.mp4")
    if "keyframes" not in ONLY:
        continue
    # 關鍵影格：新手 3 張（平均取）+ 閘門 1 張 + 專家 3 張
    a = [f for f in files if os.path.basename(f).startswith("a_")]
    c = [f for f in files if os.path.basename(f).startswith("c_")]
    pick = [a[len(a) * i // 3] for i in range(3)] + [None] + [c[len(c) // 6], c[len(c) // 2], c[-1]]
    tiles = []
    for p in pick:
        if p is None:
            if not key:
                continue
            reason = os.path.basename(key[0]).rsplit("_", 1)[1][:-4]
            tiles.append(caption(zoom(Image.open(key[0]).convert("RGB")), f"閘門觸發：{reason}", COL["gate"],
                                 f"第 {step_of(key[0])} 步 → 專家接手"))
            continue
        lab = ("新手" if os.path.basename(p).startswith("a_") else "專家") + f" 第 {step_of(p)} 步"
        tiles.append(caption(zoom(Image.open(p).convert("RGB")), lab, COL["policy"] if lab.startswith("新手") else COL["expert"]))
    # 2 列排版：上排新手 3 張 + 閘門，下排專家 3 張
    w, h = tiles[0].size; g = 10
    strip = Image.new("RGB", (4 * w + 3 * g, 2 * h + g + 46), "white")
    ImageDraw.Draw(strip).text((10, 8), f"自動閘門 HG-DAgger 接手過程（第 1 輪 attempt {aid}，新手 cup-act-r1r2r3a；結果：{ZH.get(r['outcome'], r['outcome'])}）",
                               font=f_small, fill=(25, 25, 25))
    for i, t in enumerate(tiles):
        row, col = (0, i) if i < 4 else (1, i - 4)
        strip.paste(t, (col * (w + g), 46 + row * (h + g)))
    strip.save(f"{FIG}/takeover_keyframes_{aid}.png"); print("written:", f"{FIG}/takeover_keyframes_{aid}.png")

# 2) 同一個測試場景、三個模型並排（只用前方相機）
models = [("r1r2", "r1r2（40%）"), ("r1r2r3ab", "r1r2r3ab 第 1 輪（82%）"), ("r1r2r3abb2", "r1r2r3abb2 第 2 輪（92%）")]
side = {}
for m, _ in models:
    side[m] = {r["attempt"]: r for r in map(json.loads, open(f"outputs/hgdagger/video-eval-{m}.jsonl"))}
for ep in (sorted(side[models[0][0]]) if "eval" in ONLY else []):
    seqs = [sorted(glob.glob(f"outputs/hgdagger/video-eval-{m}_frames/{ep:04d}/a_*.png")) for m, _ in models]
    if not all(seqs):
        continue
    L = max(len(s) for s in seqs) + FPS * 2
    tmp = f"{TMP}/eval_{ep}"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    for i in range(L):
        panels = []
        for (m, label), seq in zip(models, seqs):
            r = side[m][ep]
            done = i >= len(seq)
            img = zoom(Image.open(seq[min(i, len(seq) - 1)]).convert("RGB"))
            if done:
                ok = r["outcome"] == "policy_success"
                panels.append(caption(img, f"{label}", COL["ok"] if ok else COL["bad"],
                                      f"結束：{ZH.get(r['outcome'], r['outcome'])}（第 {r['policy_steps']} 步）"))
            else:
                panels.append(caption(img, f"{label}", COL["policy"], f"第 {step_of(seq[i])} 步"))
        w, h = panels[0].size
        frame = Image.new("RGB", (3 * w + 20, h + 50), "white")
        d = ImageDraw.Draw(frame)
        d.text((12, 8), f"同一個測試場景（eval 檔 seed 42 第 {ep} 題，藍杯在最遠的角落），三個模型各自執行、不接手",
               font=f_small, fill=(25, 25, 25))
        for k, p in enumerate(panels):
            frame.paste(p, (k * (w + 10), 50))
        frame.save(f"{tmp}/{i:05d}.png")
    encode(tmp, f"{VID}/same_scene_eval{ep}_3models.mp4")
shutil.rmtree(TMP, ignore_errors=True)

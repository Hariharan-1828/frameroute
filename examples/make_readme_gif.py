"""
Render assets/demo.gif from a real frameroute run on a synthetic slide clip.

The clip is generated here (no third-party footage): five slides, bullets that
appear one at a time, and a 0.5 s pop-up in the middle of a long static
stretch. The router runs on it exactly as a user would call it.

    pip install -e . pillow
    python examples/make_readme_gif.py            # writes assets/demo.gif
"""
import os, sys, tempfile, cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from frameroute import analyze_video, FrameRouter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VID = os.path.join(tempfile.gettempdir(), "frameroute_synthetic_lecture.mp4")
FPS, W, H = 10, 640, 360
rng = np.random.default_rng(7)

def font(sz, bold=False):
    for f in (["C:/Windows/Fonts/segoeuib.ttf"] if bold else []) + ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]:
        if os.path.exists(f): return ImageFont.truetype(f, sz)
    return ImageFont.load_default()

SLIDES = [
    ("Video AI is expensive", ["1 hour at 1 fps = 3,600 model calls", "Most frames look the same"]),
    ("Sample in change, not in time", ["Cheap signals on a 160x90 frame", "Spend calls where the video changes"]),
    ("Signals", ["Structural delta", "Edge change", "Ego-motion compensation"]),
    ("Budget router", ["Equal-area cuts of cumulative novelty", "Hard triggers keep short events", "Max-gap keeps coverage"]),
    ("Results", ["67-74% fewer calls than every frame", "Retrieval held on two lectures"]),
]
def slide(i, reveal=99, alert=False):
    t, bullets = SLIDES[i]
    im = Image.new("RGB", (W, H), (246, 247, 250)); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 56], fill=(28, 39, 66)); d.text((24, 12), t, font=font(26, True), fill="white")
    for k, b in enumerate(bullets[:reveal]):
        d.ellipse([30, 96 + k*54, 40, 106 + k*54], fill=(66, 110, 235)); d.text((54, 84 + k*54), b, font=font(22), fill=(30, 34, 45))
    d.text((W-70, H-30), f"{i+1}/{len(SLIDES)}", font=font(16), fill=(140, 145, 160))
    if alert:
        d.rounded_rectangle([W-250, H-110, W-20, H-50], 10, fill=(220, 53, 69)); d.text((W-232, H-97), "Q&A: question raised", font=font(18, True), fill="white")
    return np.array(im)[:, :, ::-1]

# script: (slide, seconds, reveal, alert-window)
script = [(0, 8, 99), (1, 6, 1), (1, 5, 2), (2, 9, 99), (3, 4, 1), (3, 4, 2), (3, 6, 3), (4, 10, 99)]
frames = []
for s, sec, rev in script:
    base = slide(s, rev)
    for _ in range(int(sec * FPS)): frames.append(base)
# a 0.5 s event in the middle of a long static stretch (slide 3 "Signals")
start = sum(int(x[1]*FPS) for x in script[:3]) + 45
for k in range(start, start + 5): frames[k] = slide(2, 99, alert=True)
wr = cv2.VideoWriter(VID, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for f in frames:
    n = rng.normal(0, 1.0, f.shape)
    wr.write(np.clip(f.astype(np.float32) + n, 0, 255).astype(np.uint8))
wr.release()

track = analyze_video(VID, weights="static_cam")
sel = FrameRouter(min_gap_sec=1.0).select(track, budget=10, policy="hybrid")
picks = {p.idx: p for p in sel.picks}
N = track.n_frames_total
nov = np.array([s.novelty for s in track.signals]); idxs = np.array([s.idx for s in track.signals])
uni = set(np.linspace(0, N - 1, len(picks)).round().astype(int))
print("frames", N, "picks", sorted(picks), [p.reason for p in sel.picks])
hit_alert = any(start <= i < start + 5 for i in picks); uni_alert = any(start <= i < start + 5 for i in uni)
print("alert caught: frameroute", hit_alert, "uniform", uni_alert)

# ---- render ----
CW, CH = 1000, 560
BG, FG, DIM, BLUE, GREY, LINE = (11, 13, 18), (236, 238, 242), (140, 147, 160), (91, 140, 255), (110, 116, 128), (40, 44, 54)
cap = cv2.VideoCapture(VID)
raw = []
while True:
    ok, f = cap.read()
    if not ok: break
    raw.append(f[:, :, ::-1])
VW, VH = 600, 338; vx, vy = 24, 58
gx0, gx1, gy0, gy1 = 24, CW - 24, 430, 536
def X(i): return gx0 + (gx1 - gx0) * i / (N - 1)
nmax = max(nov.max(), 1e-6)
pts = [(X(i), gy1 - (gy1 - gy0) * v / nmax) for i, v in zip(idxs, nov)]
thumbs = []
out = []
for i in range(0, N, 2):
    im = Image.new("RGB", (CW, CH), BG); d = ImageDraw.Draw(im)
    d.text((24, 16), "frameroute", font=font(22, True), fill=FG)
    d.text((150, 21), "decides which frames are worth an expensive model call", font=font(15), fill=DIM)
    fr = Image.fromarray(raw[i]).resize((VW, VH))
    im.paste(fr, (vx, vy))
    recent = [j for j in picks if i - 3 <= j <= i]
    col = BLUE if recent else LINE
    d.rectangle([vx - 3, vy - 3, vx + VW + 2, vy + VH + 2], outline=col, width=3)
    if recent:
        d.rounded_rectangle([vx + 12, vy + 12, vx + 190, vy + 44], 8, fill=BLUE)
        d.text((vx + 24, vy + 17), "SENT TO MODEL", font=font(16, True), fill=(4, 18, 31))
    for j in sorted(picks):
        if j <= i and j not in [t[0] for t in thumbs]: thumbs.append((j, Image.fromarray(raw[j]).resize((160, 90))))
    px = vx + VW + 24
    d.text((px, vy - 2), "Calls spent", font=font(15), fill=DIM)
    d.text((px, vy + 18), f"{len(thumbs)}", font=font(40, True), fill=FG)
    d.text((px + 60 + 14 * (len(thumbs) >= 10), vy + 40), f"of {i+1} frames seen", font=font(15), fill=DIM)
    for k, (j, th) in enumerate(thumbs):
        cx, cy = px + (k % 2) * 172, vy + 80 + (k // 2) * 56
        im.paste(th.resize((160, 50)), (cx, cy))
        d.text((cx + 4, cy + 32), f"{j / FPS:.1f}s", font=font(12, True), fill=(20, 20, 20))
    d.text((24, gy0 - 30), "Novelty (cheap CPU signal)", font=font(14), fill=DIM)
    d.text((300, gy0 - 30), "\u25cf frameroute picks", font=font(14), fill=BLUE)
    d.text((450, gy0 - 30), "| uniform picks, same budget", font=font(14), fill=GREY)
    d.line([(gx0, gy1), (gx1, gy1)], fill=LINE, width=1)
    d.line(pts, fill=(64, 72, 90), width=2)
    seen = [p for p, ii in zip(pts, idxs) if ii <= i]
    if len(seen) > 1: d.line(seen, fill=(56, 225, 214), width=2)
    for u in uni: d.line([(X(u), gy1 + 2), (X(u), gy1 + 14)], fill=GREY, width=2)
    for j in picks:
        x = X(j); y = pts[int(np.searchsorted(idxs, j))][1] if j in set(idxs) else gy1
        r = 6 if j <= i else 4
        d.ellipse([x - r, y - r, x + r, y + r], fill=BLUE if j <= i else (45, 60, 100))
    d.line([(X(i), gy0 - 6), (X(i), gy1)], fill=FG, width=1)
    out.append(im)
for _ in range(14): out.append(out[-1])
pal = [o.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for o in out]
dest = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "assets", "demo.gif")
pal[0].save(dest, save_all=True, append_images=pal[1:], duration=[110] * (len(pal) - 14) + [200] * 14, loop=0, optimize=True)
print("gif", dest, round(os.path.getsize(dest) / 1e6, 2), "MB", len(pal), "frames")

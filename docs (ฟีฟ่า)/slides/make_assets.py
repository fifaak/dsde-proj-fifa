"""Real-data visuals for the slides: sample frames, EDA charts, data previews, a detection example, labelled crops,
a camera map and limitation examples. Needs the raw images in data/cctv_images (bash models/download.sh --data).
Run from the repo root:
    python "docs (ฟีฟ่า)/slides/make_assets.py"
Writes docs (ฟีฟ่า)/slides/img/real_*.png. Style matches make_figs.py.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

IMG = Path(__file__).parent / "img"
FONT = "/System/Library/Fonts/SukhumvitSet.ttc"
RED, BLUE, GREY, INK, MUTED, GRID, SURFACE = "#e5484d", "#2a78d6", "#c9cbd3", "#1c2024", "#60646c", "#e8e8ec", "#fcfcfd"
TIER1 = [11, 26, 36, 68, 75, 112, 119, 188]
plt.rcParams.update({
    "font.family": ["Sukhumvit Set", "Thonburi", "DejaVu Sans"], "font.size": 16, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def font(size):
    return ImageFont.truetype(FONT, size)


def caption(im, text, size=26):
    """Dark band with a white caption along the bottom of a frame."""
    im = im.convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    h = size + 16
    d.rectangle([0, im.height - h, im.width, im.height], fill=(20, 22, 26, 210))
    d.text((10, im.height - h + 6), text, fill=(255, 255, 255), font=font(size))
    return im


def grid(tiles, cols, gap=10, bg=SURFACE):
    w, h = tiles[0].size
    rows = -(-len(tiles) // cols)
    out = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap), bg)
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * (w + gap), (i // cols) * (h + gap)))
    return out


def frame(path, size=(528, 432)):
    return Image.open(path).convert("RGB").resize(size, Image.BICUBIC)


def samples(c, ctx):
    """Slide 3: what the data looks like - 12 normal frames (different cameras and hours) + 6 hard cases."""
    rng = np.random.default_rng(3)
    ok = c[~(c.very_dark | c.blurry | c.stale_repeat | c.system_outage)].copy()
    ok["ts"] = pd.to_datetime(ok.timestamp)
    tiles, used = [], set()
    for hr in [6, 7, 8, 9, 11, 12, 14, 15, 16, 17, 18, 19]:     # one camera per hour, never repeated
        pool = ok[(ok.hour == hr) & ~ok.camera_id.isin(used)]
        r = pool.iloc[rng.integers(len(pool))]
        used.add(r.camera_id)
        tiles.append(caption(frame(r.path), f"{r.ts:%H:%M} · กล้อง {r.camera_id}"))
    wet = ctx[ctx.rain_mm >= 3][["camera_id", "date", "hour"]]
    rainy = ok.merge(wet, on=["camera_id", "date", "hour"])
    hard = [(ok[ok.hour >= 20], "กลางคืน · ไฟจ้า"), (ok[(ok.hour >= 19) & (ok.hour < 20)], "พลบค่ำ"),
            (rainy, "ฝนตก · ถนนเปียก"), (c[c.very_dark], "มืดผิดปกติ"), (c[c.blurry], "ภาพเบลอ"),
            (c[c.stale_repeat], "ภาพค้างซ้ำ")]
    for df, txt in hard:
        r = df.iloc[rng.integers(len(df))]
        tiles.append(caption(frame(r.path), txt))
    grid(tiles, 6, gap=8).save(IMG / "real_samples.jpg", quality=86)


def coverage(c):
    """Slide EDA: frames per date x hour (all cameras) - outage and night gaps are visible."""
    t = c.assign(d=pd.to_datetime(c.timestamp).dt.strftime("%a %d")).pivot_table(
        index="d", columns="hour", values="path", aggfunc="count").reindex(columns=range(6, 22))
    order = sorted(t.index, key=lambda s: s.split()[1])
    t = t.loc[order]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    im = ax.imshow(t.values, cmap="Reds", aspect="auto", vmin=0)
    ax.set_xticks(range(t.shape[1]), [f"{h:02d}" for h in t.columns])
    ax.set_yticks(range(t.shape[0]), t.index)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    r = order.index([d for d in order if d.endswith("27")][0])
    ax.add_patch(plt.Rectangle((-0.5, r - 0.5), 3, 1, fill=False, ec=INK, lw=2))
    ax.text(2.7, r, "  ← ระบบล่ม 06:00–08:50", va="center", color="white", fontsize=15, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("ภาพต่อชั่วโมง (100 กล้อง)", color=MUTED)
    ax.set_xlabel("ชั่วโมง")
    fig.tight_layout()
    fig.savefig(IMG / "real_eda_coverage.png", dpi=200)
    plt.close(fig)


def brightness(c):
    """Slide EDA: median brightness by hour - why night recall drops."""
    b = c.groupby("hour").brightness.median()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.axvspan(18.5, 21.5, color="#eef0f3", lw=0)
    ax.plot(b.index, b.values, color=RED, lw=2.5, marker="o", ms=7, mec=SURFACE, mew=2)
    ax.text(20, b.max() * 0.98, "มืด", ha="center", va="top", color=MUTED, fontsize=15)
    ax.set_xticks(range(6, 22, 2), [f"{h:02d}" for h in range(6, 22, 2)])
    ax.set_xlim(5.5, 21.5)
    ax.set_ylim(0, b.max() * 1.1)
    ax.set_xlabel("ชั่วโมง")
    ax.set_ylabel("ความสว่างเฉลี่ย (0–255)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(IMG / "real_eda_brightness.png", dpi=200)
    plt.close(fig)


def quality(c):
    """Slide EDA: quality flags as ranked bars."""
    q = pd.Series({"ภาพค้างซ้ำ": c.stale_repeat.sum(), "ระบบล่ม": c.system_outage.sum(),
                   "เบลอ": c.blurry.sum(), "มืดผิดปกติ": c.very_dark.sum()}).sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(q.index, q.values, color=[GREY, GREY, GREY, RED], height=0.6)
    for y, v in enumerate(q.values):
        ax.text(v + 30, y, f"{v:,}", va="center", fontsize=15, color=INK)
    ax.set_xlim(0, q.max() * 1.2)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("จำนวนภาพที่ติดธง (จาก 61,319)")
    fig.tight_layout()
    fig.savefig(IMG / "real_eda_quality.png", dpi=200)
    plt.close(fig)


def camera_map(tier=False):
    """Slides 4 / 15: camera positions on the Esri dark basemap with the study zone."""
    bm = np.load("data_out/basemap_esri_darkgray_zone.npz")
    x0, x1, y0, y1 = bm["ext"]
    g = pd.read_csv("data_out/cameras_geo.csv")
    R = 6378137.0
    g["x"] = np.radians(g.lon) * R
    g["y"] = np.log(np.tan(np.pi / 4 + np.radians(g.lat) / 2)) * R
    zone = json.loads(Path("config/ban_zone.geojson").read_text())
    geom = zone["features"][0]["geometry"] if "features" in zone else zone
    ring = np.array(geom["coordinates"][0] if geom["type"] == "Polygon" else geom["coordinates"][0][0])
    zx, zy = np.radians(ring[:, 0]) * R, np.log(np.tan(np.pi / 4 + np.radians(ring[:, 1]) / 2)) * R
    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.imshow(bm["img"], extent=(x0, x1, y0, y1), origin="upper")
    ax.fill(zx, zy, color=RED, alpha=0.12, lw=0)
    ax.plot(zx, zy, color=RED, lw=1.5, ls="--")
    if tier:
        by = pd.read_csv("analysis (พัท)/ban_effect/by_camera.csv")[["camera_id", "ban_sightings"]]
        g = g.merge(by, on="camera_id", how="left").fillna({"ban_sightings": 0})
        ax.scatter(g.x, g.y, s=8 + g.ban_sightings * 1.4, color="#f2a1a3", alpha=0.6, lw=0)
        t = g[g.camera_id.isin(TIER1)]
        ax.scatter(t.x, t.y, s=60 + t.ban_sightings * 1.6, color=RED, edgecolor="white", lw=1.5, zorder=3)
        t = t.assign(lbl=t.camera_id.astype(str))
        for r in t.itertuples():
            ax.annotate(r.lbl, (r.x, r.y), xytext=(8, 6), textcoords="offset points", color="white",
                        fontsize=15, fontweight="bold")
    else:
        ax.scatter(g.x, g.y, s=26, color="white", edgecolor=RED, lw=1.2, zorder=3)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_axis_off()
    ax.text(x1 - 300, y0 + 300, "Basemap © Esri, HERE, Garmin, © OpenStreetMap contributors", color="#9aa0a6",
            fontsize=9, ha="right", va="bottom")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(IMG / ("real_map_tier1.png" if tier else "real_map_cameras.png"), dpi=200)
    plt.close(fig)


def rain_week():
    """Slide 4: one scraped source as data - city-level hourly rain over the study week."""
    w = pd.read_csv("data_out/weather_hourly.csv", encoding="utf-8-sig")
    w["timestamp"] = pd.to_datetime(w.timestamp.str[:16])          # local Bangkok time, offset dropped
    w = w[(w.timestamp >= "2026-08-25") & (w.timestamp < "2026-09-01")]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.bar(w.timestamp, w.rain_mm, width=0.035, color=BLUE)
    ax.set_ylabel("ฝน (มม./ชม.)")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%a %d"))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(IMG / "real_rain_week.png", dpi=200)
    plt.close(fig)


def detection_example(v):
    """Slide 6: one real frame with every YOLO box (grey) and the heavy trucks (red)."""
    h = pd.read_parquet("data_out/heavy_sightings.parquet")
    cand = h[h.in_ban6 & (h.p_heavy >= 0.95) & ((h.y2 - h.y1) >= 45)].path.value_counts()
    det = pd.read_parquet("data_out/detections.parquet")
    n = det.path.value_counts()
    best = max(cand.index[:60], key=lambda p: n.get(p, 0) + 4 * cand[p])
    S = 3
    im = Image.open(best).convert("RGB").resize((352 * S, 288 * S), Image.BICUBIC)
    d = ImageDraw.Draw(im)
    for r in det[det.path == best].itertuples():
        d.rectangle([r.x1 * S, r.y1 * S, r.x2 * S, r.y2 * S], outline=(210, 214, 220), width=2)
    for r in h[(h.path == best) & h.in_ban6].itertuples():
        d.rectangle([r.x1 * S, r.y1 * S, r.x2 * S, r.y2 * S], outline=(229, 72, 77), width=5)
        tag = f"heavy {r.p_heavy:.2f}"
        tw = d.textlength(tag, font=font(24))
        d.rectangle([r.x1 * S, r.y1 * S - 34, r.x1 * S + tw + 14, r.y1 * S], fill=(229, 72, 77))
        d.text((r.x1 * S + 7, r.y1 * S - 32), tag, fill="white", font=font(24))
    ts = pd.Timestamp(h[h.path == best].timestamp.iloc[0])
    cam = h[h.path == best].camera_id.iloc[0]
    im = caption(im, f"กล้อง {cam} · {ts:%d/%m %H:%M} · กรอบเทา = YOLO ทุกคัน · แดง = รถหนักในช่วงห้าม", 26)
    im.save(IMG / "real_detection.jpg", quality=90)


def crops_by_class():
    """Slide 8: real labelled crops per class from the 500-crop set (eval500) - what the classifier has to tell apart."""
    lab = pd.read_csv("modeling (พัท)/eval500/sample.csv").merge(pd.read_csv("modeling (พัท)/eval500/labels_sonnet.csv"), on="id")
    names = {"H": "รถหนัก · heavy", "L": "รถเล็ก / กระบะ / ตู้ · light", "B": "รถบัส · bus", "O": "อื่นๆ · other"}
    rng = np.random.default_rng(7)
    blocks = []
    for cls in ["H", "L", "B", "O"]:
        sub = lab[(lab.label == cls) & ((lab.y2 - lab.y1) >= 48)]
        pick = sub.iloc[rng.choice(len(sub), 5, replace=False)]
        tiles = []
        for r in pick.itertuples():
            im = Image.open(r.path).convert("RGB")
            w, hgt = r.x2 - r.x1, r.y2 - r.y1
            box = (max(0, r.x1 - .15 * w), max(0, r.y1 - .15 * hgt), min(im.width, r.x2 + .15 * w),
                   min(im.height, r.y2 + .15 * hgt))
            cr = im.crop(box)
            sz = max(cr.size)
            sq = Image.new("RGB", (sz, sz), (40, 44, 50))
            sq.paste(cr, ((sz - cr.width) // 2, (sz - cr.height) // 2))
            tiles.append(sq.resize((180, 180), Image.BICUBIC))
        strip = grid(tiles, 5, gap=8)
        blk = Image.new("RGB", (strip.width, strip.height + 56), SURFACE)
        ImageDraw.Draw(blk).text((0, 4), names[cls], fill=(229, 72, 77) if cls == "H" else (28, 32, 36), font=font(36))
        blk.paste(strip, (0, 56))
        blocks.append(blk)
    grid(blocks, 2, gap=48).save(IMG / "real_crops.png")


def wrong_example():
    """Slide 14: the highest-scoring WRONG reported violation of the 150-crop sample, in the evidence-image style."""
    import sys
    sys.path.insert(0, str(Path(__file__).parents[2] / "modeling (พัท)" / "eval150"))
    import labels_lists as LL
    s = pd.read_csv("modeling (พัท)/eval150/sample.csv")
    s["label"] = [("H" if i in LL.H else "B" if i in LL.B else "O" if i in LL.O else "U" if i in LL.U else "L") for i in s.id]
    r = s[s.label.isin(["L", "B", "O"])].sort_values("p_heavy", ascending=False).iloc[0]
    S = 2
    im = Image.open(r.path).convert("RGB").resize((352 * S, 288 * S), Image.BICUBIC)
    d = ImageDraw.Draw(im)
    d.rectangle([r.x1 * S, r.y1 * S, r.x2 * S, r.y2 * S], outline=(229, 72, 77), width=3)
    im = caption(im, f"กล้อง {r.camera_id} · {pd.Timestamp(r.timestamp):%d/%m %H:%M} · p = {r.p_heavy:.2f} แต่เป็นรถเล็ก", 24)
    im.save(IMG / "wrong_example.jpg", quality=90)


def limits(c):
    """Slide 16: three real frames behind the main limitations."""
    h = pd.read_parquet("data_out/heavy_sightings.parquet")
    tiny = h[h.in_ban6 & ((h.y2 - h.y1) < 24)].sample(1, random_state=2).iloc[0]
    im = Image.open(tiny.path).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle([tiny.x1 - 2, tiny.y1 - 2, tiny.x2 + 2, tiny.y2 + 2], outline=(229, 72, 77), width=2)
    small = caption(im.resize((528, 432), Image.BICUBIC), f"รถหนักไกล สูงแค่ {int(tiny.y2 - tiny.y1)} px")
    night = c[(c.hour >= 20) & ~c.very_dark].sample(1, random_state=5).iloc[0]
    import sys
    sys.path.insert(0, str(Path(__file__).parents[2] / "modeling (พัท)" / "eval150"))
    import labels_lists as LL
    e = pd.read_csv("modeling (พัท)/eval150/sample.csv")
    e["label"] = [("H" if i in LL.H else "B" if i in LL.B else "O" if i in LL.O else "U" if i in LL.U else "L") for i in e.id]
    r = e[e.label == "L"].sort_values("p_heavy", ascending=False).iloc[0]
    im2 = Image.open(r.path).convert("RGB")
    ImageDraw.Draw(im2).rectangle([r.x1 - 2, r.y1 - 2, r.x2 + 2, r.y2 + 2], outline=(229, 72, 77), width=2)
    van = im2.resize((528, 432), Image.BICUBIC)
    grid([small, caption(frame(night.path), "กลางคืน · ไฟหน้ารถจ้า"),
          caption(van, f"รถเล็กถูกนับเป็นรถหนัก (p = {r.p_heavy:.2f})")], 3).save(IMG / "real_limits.jpg", quality=88)


if __name__ == "__main__":
    c = pd.read_csv("data_out/images_clean.csv")
    ctx = pd.read_csv("data_out/context_camera_hour.csv")
    samples(c, ctx)
    coverage(c)
    quality(c)
    camera_map(False)
    camera_map(True)
    rain_week()
    detection_example(None)
    crops_by_class()
    limits(c)
    wrong_example()
    print("assets ->", IMG)

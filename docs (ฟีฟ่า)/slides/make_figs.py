"""Charts and images for the slide deck, in one shared style. Run from the repo root (after the pipeline and
analysis outputs exist):
    python "docs (ฟีฟ่า)/slides/make_figs.py"
Writes docs (ฟีฟ่า)/slides/img/*. The deck is slides.html; build the PDF with build_pdf.mjs.

Style: thin marks, hairline solid grid, no top/right spines, one sans font. Red = the point of the slide,
grey = context, blue = the comparison series. Palette checked with the dataviz validator (#e5484d / #2a78d6 pass
CVD and contrast on the light surface).
"""
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

IMG = Path(__file__).parent / "img"
RED, BLUE, GREY, BAND = "#e5484d", "#2a78d6", "#c9cbd3", "#feebec"
INK, MUTED, GRID, SURFACE = "#1c2024", "#60646c", "#e8e8ec", "#fcfcfd"
BAN_WINDOWS = [(6, 9), (16, 20)]
PEAK = [7, 8, 16, 17]
TIER1 = {11, 26, 36, 68, 75, 112, 119, 188}
SHORT = {11: "ราชวิถี ซ.6", 75: "แยกรัชดา–นราธิวาส", 68: "วรจักร", 26: "แยกบุคคโล–มไหสวรรย์", 32: "แยกบางยี่เรือ",
         188: "พระราม 3", 1112: "แยกสุทธิสาร (วิภาวดี)", 119: "แยกรัชดา–สุทธิสาร", 219: "รัชดาภิเษก ซ.14",
         256: "เพชรบุรี ซ.27", 112: "แยกเทียมร่วมมิตร", 36: "แยกรัชดา–ราชพฤกษ์", 1103: "แยกรัชดา–ราชพฤกษ์ (2)",
         1060: "ถ.กรุงเกษม"}

plt.rcParams.update({
    "font.family": ["Sukhumvit Set", "Thonburi", "DejaVu Sans"], "font.size": 17,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.linewidth": 1.2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.labelpad": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(IMG / name, dpi=200)
    plt.close(fig)


def shade_ban(ax, label_y=None):
    for s, e in BAN_WINDOWS:
        ax.axvspan(s - 0.5, e - 0.5, color=BAND, lw=0, zorder=0)
        if label_y is not None:
            ax.text((s + e - 1) / 2, label_y, "ช่วงห้าม 6 ล้อ", ha="center", va="top", color=RED, fontsize=15)


def by_hour(h):
    """Slide 9: when. Counts per hour, ban-window hours only exist, peak hours in red."""
    v = h[h.in_ban6]
    n = v.groupby(v.hour).size().reindex(range(6, 21), fill_value=0)
    fig, ax = plt.subplots(figsize=(11, 6))
    top = n.max() * 1.18
    shade_ban(ax, label_y=top * 0.98)
    ax.bar(n.index, n.values, width=0.72, color=[RED if x in PEAK else GREY for x in n.index], zorder=2)
    for x in (8, 16, 17):                                   # label the extremes only
        ax.text(x, n[x] + top * 0.015, f"{n[x]:,}", ha="center", va="bottom", fontsize=16, color=INK)
    ax.text(12, top * 0.30, "นอกช่วงห้าม\nไม่นับเป็นการฝ่าฝืน", ha="center", color=MUTED, fontsize=15)
    ax.set_xlim(5.4, 20.6)
    ax.set_ylim(0, top)
    ax.set_xticks(range(6, 21), [f"{x:02d}" for x in range(6, 21)])
    ax.set_xlabel("ชั่วโมง · วันธรรมดา · ในเขตห้าม")
    ax.set_ylabel("ครั้งที่พบ")
    ax.grid(axis="x", visible=False)
    save(fig, "by_hour.png")
    return n[PEAK].sum() / n.sum()


def top_cameras():
    """Slide 10: where. Top 10 cameras by ban-window sightings, Tier 1 in red."""
    c = pd.read_csv("analysis (พัท)/ban_effect/by_camera.csv").head(10).iloc[::-1]
    names = [f"{SHORT.get(int(i), n.replace('-', ' ')[:20])}  ({int(i)})" for i, n in zip(c.camera_id, c.camera_name)]
    fig, ax = plt.subplots(figsize=(10, 6.4))
    ax.barh(names, c.ban_sightings, height=0.68, zorder=2,
            color=[RED if i in TIER1 else GREY for i in c.camera_id])
    for y, s in enumerate(c.ban_sightings):
        ax.text(s + 3, y, f"{s:.0f}", va="center", fontsize=15, color=INK)
    ax.set_xlim(0, c.ban_sightings.max() * 1.15)
    ax.set_xlabel("ครั้งที่พบในช่วงห้าม")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=15, labelcolor=INK)
    save(fig, "top_cameras.png")


def concentration(h):
    """Slide 10: concentration. Cumulative share of sightings by camera rank."""
    s = h[h.in_ban6].camera_id.value_counts().to_numpy()
    cum = np.r_[0, s.cumsum() / s.sum()] * 100
    k = int((cum < 50).sum())
    fig, ax = plt.subplots(figsize=(8, 6.4))
    ax.plot(np.arange(len(cum)), cum, color=RED, lw=2.5, zorder=3)
    ax.plot([0, len(s)], [0, 100], color=GREY, lw=1.5, zorder=2)
    ax.text(len(s) * 0.55, 34, "ถ้ากระจายเท่ากัน\nทุกกล้อง", color=MUTED, fontsize=14)
    ax.plot([k, k], [0, 50], color=RED, lw=1, zorder=2)
    ax.plot([0, k], [50, 50], color=RED, lw=1, zorder=2)
    ax.scatter([k], [50], s=70, color=RED, edgecolor=SURFACE, linewidth=2, zorder=4)
    ax.text(k + 2.5, 45, f"{k} กล้องแรก = 50%", color=INK, fontsize=17, va="top")
    ax.set_xlim(0, len(s))
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel(f"จำนวนกล้อง (เรียงจากเจอมากสุด, ทั้งหมด {len(s)})")
    ax.set_ylabel("สัดส่วนสะสมของครั้งที่พบ")
    save(fig, "concentration.png")
    return k


def ban_profile():
    """Slide 11: ban effect. Heavy trucks per frame by hour, weekday vs weekend, inside the zone."""
    a = pd.read_csv("data_out/agg_camera_hour.csv")
    z = a[a.in_zone]
    p = z.groupby(["weekday", "hour"]).apply(lambda d: d.heavy.sum() / d.frames.sum(), include_groups=False)
    fig, ax = plt.subplots(figsize=(11, 6))
    top = p.max() * 1.28
    shade_ban(ax, label_y=top * 0.98)
    ax.text(11.5, top * 0.98, "อ้างอิง 10–14 น.", ha="center", va="top", color=MUTED, fontsize=15)
    for wd, color, label in [(True, RED, "วันธรรมดา (มีห้าม)"), (False, BLUE, "เสาร์–อาทิตย์ (ไม่มีห้าม)")]:
        s = p[wd]
        ax.plot(s.index, s.values, color=color, lw=2.5, marker="o", ms=7, mec=SURFACE, mew=2, zorder=3)
        y = s.loc[13]
        ax.text(13, y + (0.035 if wd else -0.04), label, color=color, fontsize=16, ha="center",
                va="bottom" if wd else "top")
    ax.set_xlim(5.5, 21.5)
    ax.set_ylim(0, top)
    ax.set_xticks(range(6, 22), [f"{x:02d}" for x in range(6, 22)])
    ax.set_xlabel("ชั่วโมง · ในเขตห้าม")
    ax.set_ylabel("รถหนักต่อภาพ")
    ax.grid(axis="x", visible=False)
    save(fig, "ban_profile.png")


def copy_assets():
    from PIL import Image
    shutil.copy("docs (ฟีฟ่า)/architecture.png", IMG / "architecture.png")
    shutil.copy("insights (ม่อน)/insights_figs/fig5_ai_error_gallery.png", IMG / "real_errors.png")
    for name in ["cam11_20260828_1610", "cam36_20260831_0710", "cam112_20260827_1725"]:
        shutil.copy(f"insights (ม่อน)/evidence/{name}.jpg", IMG / f"{name}.jpg")
    clip = Path("data_out/truck_violations.mp4")        # last frame of the clip: zone + all sightings
    if clip.exists():
        import subprocess, tempfile
        with tempfile.TemporaryDirectory() as t:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.2", "-i", str(clip), "-frames:v", "1",
                            f"{t}/f.png"], check=True)
            Image.open(f"{t}/f.png").convert("RGB").crop((20, 120, 1170, 875)).save(IMG / "zone_map.jpg", quality=90)
    try:                                                # QR to the repo for the closing slide
        import qrcode, qrcode.image.svg
        qrcode.make("https://github.com/fifaak/dsde-proj-fifa", image_factory=qrcode.image.svg.SvgPathImage,
                    box_size=20, border=1).save(IMG / "repo_qr.svg")
    except ImportError:
        pass
    dash = Path("data_out/dashboard_map.png")       # screenshot of the Streamlit app, if present
    if dash.exists():
        im = Image.open(dash)
        im.crop((int(im.width * 0.225), 0, im.width, int(im.height * 0.97))).save(IMG / "dashboard.png")


if __name__ == "__main__":
    IMG.mkdir(exist_ok=True)
    for old in ["road_hotspots.png", "cross_validation.png", "day_night.png"]:
        (IMG / old).unlink(missing_ok=True)
    h = pd.read_parquet("data_out/heavy_sightings.parquet")
    print(f"peak share {by_hour(h):.3f}, cameras for half {concentration(h)}")
    top_cameras()
    ban_profile()
    copy_assets()
    print("figures ->", IMG)

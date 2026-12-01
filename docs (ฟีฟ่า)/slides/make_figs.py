"""Figures and images for the slide deck. Run from the repo root (after the pipeline and analysis outputs exist):
    python "docs (ฟีฟ่า)/slides/make_figs.py"
Writes docs (ฟีฟ่า)/slides/img/*.png. The deck itself is slides.html; build the PDF with build_pdf.mjs.
"""
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

IMG = Path(__file__).parent / "img"
RED, GREY, INK = "#e5484d", "#b9bbc6", "#1c2024"
plt.rcParams.update({"font.family": ["Sukhumvit Set", "Thonburi", "Noto Sans Thai", "DejaVu Sans"],
                     "font.size": 15, "axes.spines.top": False, "axes.spines.right": False})


def by_hour(h):
    v = h[h.in_ban6]
    n = v.groupby(v.hour).size().reindex(range(6, 21), fill_value=0)
    peak = {7, 8, 16, 17}
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(n.index, n.values, color=[RED if x in peak else GREY for x in n.index], width=0.75)
    for x, y in n.items():
        if y:
            ax.text(x, y + 10, f"{y:,}", ha="center", fontsize=13, color=INK)
    share = n[list(peak)].sum() / n.sum()
    ax.set_title(f"07–09 น. และ 16–18 น. รวม {share:.0%} ของ {n.sum():,} ครั้งที่พบ", loc="left", fontsize=17)
    ax.set_xticks(range(6, 21))
    ax.set_xlabel("ชั่วโมง (วันธรรมดา, ในเขตห้าม, ช่วงห้าม 6 ล้อ)")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(IMG / "by_hour.png", dpi=170)
    return share


def top_cameras():
    c = pd.read_csv("analysis (พัท)/ban_effect/by_camera.csv").head(10).iloc[::-1]
    names = [f"{int(i)} · {n.replace('-', ' ')[:30]}" for i, n in zip(c.camera_id, c.camera_name)]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.barh(names, c.ban_sightings, color=[RED if i in (11, 75, 26, 68, 119, 1112) else GREY for i in c.camera_id])
    for y, (s, r) in enumerate(zip(c.ban_sightings, c.ban_rate)):
        ax.text(s + 2, y, f"{s:.0f}  ({r:.2f}/ภาพ)", va="center", fontsize=12, color=INK)
    ax.set_xlabel("ครั้งที่พบในช่วงห้าม (วันธรรมดา)")
    ax.set_xlim(0, c.ban_sightings.max() * 1.35)
    ax.set_title("แดง = Tier 1 (ติด 10 อันดับแรกทั้ง 3 วิธีนับ)", loc="left", fontsize=15, color="#60646c")
    fig.tight_layout()
    fig.savefig(IMG / "top_cameras.png", dpi=170)


def copy_assets():
    from PIL import Image
    src = {
        "ban_profile.png": "analysis (พัท)/ban_effect/hourly_profile.png",
        "road_hotspots.png": "analysis (พัท)/evaluation/road_hotspots.png",
        "cross_validation.png": "analysis (พัท)/evaluation/cross_validation.png",
        "day_night.png": "analysis (พัท)/evaluation/day_night.png",
        "architecture.png": "docs (ฟีฟ่า)/architecture.png",
        "concentration.png": "insights (ม่อน)/insights_figs/fig4_concentration.png",
    }
    for dst, s in src.items():
        shutil.copy(s, IMG / dst)
    for name in ["cam75_20260825_0625", "cam26_20260828_1745", "cam188_20260826_1831", "cam32_20260831_0645"]:
        shutil.copy(f"insights (ม่อน)/evidence/{name}.jpg", IMG / f"{name}.jpg")
    dash = Path("data_out/dashboard_map.png")       # screenshot of the Streamlit app, if present
    if dash.exists():
        im = Image.open(dash)
        im.crop((int(im.width * 0.225), 0, im.width, im.height)).save(IMG / "dashboard.png")


if __name__ == "__main__":
    IMG.mkdir(exist_ok=True)
    h = pd.read_parquet("data_out/heavy_sightings.parquet")
    print(f"peak share {by_hour(h):.3f}")
    top_cameras()
    copy_assets()
    print("figures ->", IMG)

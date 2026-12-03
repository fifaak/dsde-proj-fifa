"""Build the presentation video from the slide PDF and the recorded takes.

    python3 "docs (ฟีฟ่า)/recorder/make_video.py"                 # all slides must be recorded
    python3 "docs (ฟีฟ่า)/recorder/make_video.py" --allow-missing # silent slide at target length for gaps (preview)

Per slide:
- a screen take (slide_NN_screen.*) is used as is, scaled and padded to 1920×1080;
- otherwise the slide image is shown for the voice take, with silence trimmed at both ends, 0.3 s lead-in and
  0.6 s tail. On a slide whose script cues the time-lapse clip (slide 15) the last 20 s show
  data_out/truck_violations.mp4, sped up to fit, while the voice continues.
Voice is high-passed and loudness-normalised (-16 LUFS). Output: docs (ฟีฟ่า)/TruckLens_presentation.mp4.
Needs ffmpeg, ffprobe and pdftoppm on PATH. Run from anywhere.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from server import AUDIO, DOCS, PDF, parse_script  # noqa: E402

ROOT = DOCS.parent
BUILD = Path(__file__).resolve().parent / "build"
OUT = DOCS / "TruckLens_presentation.mp4"
CLIP = ROOT / "data_out" / "truck_violations.mp4"
W, H, FPS = 1920, 1080, 30
CLIP_SECONDS = 20
VIDEO = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS)]
AUDIO_ENC = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
CLEAN = "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11"
TRIM = ("silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.15,areverse,"
        "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.25,areverse")
FIT = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:white,setsar=1,fps={FPS}"


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"ffmpeg failed:\n{' '.join(map(str, cmd))}\n{r.stderr[-2000:]}")


def seconds(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True).stdout.strip()
    return float(out)


def latest(pattern):
    files = sorted(AUDIO.glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-missing", action="store_true", help="silent slide at its target length for gaps")
    args = ap.parse_args()

    slides = parse_script()
    missing = [s["n"] for s in slides if not latest(f"slide_{s['n']:02d}.*") and not latest(f"slide_{s['n']:02d}_screen.*")]
    if missing and not args.allow_missing:
        sys.exit(f"ยังไม่ได้อัดหน้า: {missing}  (ใช้ --allow-missing เพื่อทำคลิปตัวอย่าง)")

    BUILD.mkdir(exist_ok=True)
    frames = BUILD / "frames"
    if not frames.exists() or frames.stat().st_mtime < PDF.stat().st_mtime:
        frames.mkdir(exist_ok=True)
        run(["pdftoppm", "-scale-to-x", str(W), "-scale-to-y", str(H), "-png", str(PDF), str(frames / "f")])
    images = sorted(frames.glob("f-*.png"))
    if len(images) != len(slides):
        sys.exit(f"PDF มี {len(images)} หน้า แต่สคริปต์มี {len(slides)} หน้า")

    parts = []
    for s, img in zip(slides, images):
        n = s["n"]
        seg = BUILD / f"seg_{n:02d}.mp4"
        screen, voice = latest(f"slide_{n:02d}_screen.*"), latest(f"slide_{n:02d}.*")
        if screen:
            run(["ffmpeg", "-y", "-v", "error", "-i", str(screen), "-vf", FIT, "-af", CLEAN, *VIDEO, *AUDIO_ENC, str(seg)])
            how = f"screen {screen.name}"
        else:
            wav = BUILD / f"voice_{n:02d}.wav"
            if voice:
                run(["ffmpeg", "-y", "-v", "error", "-i", str(voice), "-af",
                     f"{TRIM},{CLEAN},adelay=300:all=1,apad=pad_dur=0.6", "-ar", "48000", "-ac", "1", str(wav)])
                how = f"voice {voice.name}"
            else:
                run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t",
                     str(s["target"]), str(wav)])
                how = "SILENT (missing)"
            dur = seconds(wav)
            use_clip = CLIP.exists() and any("time-lapse" in line for line in s["lines"]) and dur > CLIP_SECONDS + 10
            if use_clip:
                speed = seconds(CLIP) / CLIP_SECONDS
                fc = (f"[0:v]{FIT},trim=duration={dur - CLIP_SECONDS:.3f},setpts=PTS-STARTPTS[a];"
                      f"[1:v]setpts=PTS/{speed:.4f},{FIT},trim=duration={CLIP_SECONDS},setpts=PTS-STARTPTS[b];"
                      f"[a][b]concat=n=2:v=1:a=0[v]")
                run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-framerate", str(FPS), "-t", f"{dur:.3f}", "-i", str(img),
                     "-i", str(CLIP), "-i", str(wav), "-filter_complex", fc, "-map", "[v]", "-map", "2:a",
                     *VIDEO, *AUDIO_ENC, "-t", f"{dur:.3f}", str(seg)])
                how += f" + time-lapse {CLIP_SECONDS}s"
            else:
                run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-framerate", str(FPS), "-i", str(img), "-i", str(wav),
                     "-vf", FIT, "-tune", "stillimage", *VIDEO, *AUDIO_ENC, "-t", f"{dur:.3f}", str(seg)])
        d = seconds(seg)
        flag = "  ⚠ เกินเป้า" if d > s["target"] + 10 else ""
        print(f"หน้า {n:2d}  {d:6.1f}s (เป้า {s['target']:3d}s)  {how}{flag}")
        parts.append(seg)

    lst = BUILD / "concat.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
         "-movflags", "+faststart", str(OUT)])
    total = seconds(OUT)
    print(f"\n-> {OUT}  {int(total // 60)}:{total % 60:04.1f}  {OUT.stat().st_size / 1e6:.0f} MB"
          + ("  ⚠ เกิน 15 นาที" if total > 900 else ""))


if __name__ == "__main__":
    main()

"""Build the presentation video from the slide PDF and the recorded takes.

    python3 "docs (ฟีฟ่า)/recorder/make_video.py"                 # all slides must be recorded
    python3 "docs (ฟีฟ่า)/recorder/make_video.py" --allow-missing # silent slide at target length for gaps (preview)

Per slide:
- a screen take (audio/slide_NN_screen.*) is used as is, scaled and padded to 1920×1080;
- a b-roll clip (broll/slide_NN.mp4, from record_dashboard.mjs) plays under the untrimmed voice take, and from
  broll/slide_NN.json "cut" on the time-lapse clip data_out/truck_violations.mp4 fills the rest, sped up to fit;
- otherwise the slide image is shown for the voice take, silence trimmed at both ends, 0.2 s lead-in, 0.4 s tail.
Voice is high-passed and loudness-normalised (-16 LUFS). If the total would pass --limit seconds (default 895),
every take is sped up by the same small factor (at most 6%, pitch kept) so the video fits.
Output: docs (ฟีฟ่า)/TruckLens_presentation.mp4. Needs ffmpeg, ffprobe and pdftoppm on PATH. Run from anywhere.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from server import AUDIO, DOCS, PDF, parse_script  # noqa: E402

ROOT = DOCS.parent
BUILD = HERE / "build"
BROLL = HERE / "broll"
OUT = DOCS / "TruckLens_presentation.mp4"
CLIP = ROOT / "data_out" / "truck_violations.mp4"
W, H, FPS = 1920, 1080, 30
LEAD, TAIL = 0.2, 0.4
MAX_TEMPO = 1.06
VIDEO = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS)]
AUDIO_ENC = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
CLEAN = "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11"
TRIM_END = "areverse,silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.25,areverse"
TRIM = "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.15," + TRIM_END
FIT = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,fps={FPS}"


def run(cmd):
    r = subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", *map(str, cmd)], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"ffmpeg failed:\n{' '.join(map(str, cmd))}\n{r.stderr[-2000:]}")


def seconds(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True).stdout.strip()
    return float(out)


def latest(pattern, folder=AUDIO):
    files = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def plan(s):
    n = s["n"]
    screen = latest(f"slide_{n:02d}_screen.*")
    voice = latest(f"slide_{n:02d}.*")
    broll = BROLL / f"slide_{n:02d}.mp4"
    if screen:
        return {"kind": "screen", "src": screen}
    if voice and broll.exists():
        meta = json.loads((BROLL / f"slide_{n:02d}.json").read_text()) if (BROLL / f"slide_{n:02d}.json").exists() else {}
        return {"kind": "broll", "src": voice, "broll": broll, "cut": meta.get("cut")}
    return {"kind": "voice" if voice else "silent", "src": voice}


def make_wav(s, p, tempo):
    wav = BUILD / f"voice_{s['n']:02d}.wav"
    speed = f",atempo={tempo:.4f}" if tempo != 1 else ""
    if p["kind"] == "silent":
        run(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", s["target"], wav])
    elif p["kind"] == "broll":                       # keep the start so the b-roll timing stays in sync
        run(["-i", p["src"], "-af", f"{TRIM_END},{CLEAN}{speed},apad=pad_dur={TAIL}", "-ar", 48000, "-ac", 1, wav])
    else:
        run(["-i", p["src"], "-af", f"{TRIM},{CLEAN}{speed},adelay={int(LEAD * 1000)}:all=1,apad=pad_dur={TAIL}",
             "-ar", 48000, "-ac", 1, wav])
    return wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-missing", action="store_true", help="silent slide at its target length for gaps")
    ap.add_argument("--limit", type=float, default=895, help="max total seconds before speeding up")
    args = ap.parse_args()

    slides = parse_script()
    plans = [plan(s) for s in slides]
    missing = [s["n"] for s, p in zip(slides, plans) if p["kind"] == "silent"]
    if missing and not args.allow_missing:
        sys.exit(f"ยังไม่ได้อัดหน้า: {missing}  (ใช้ --allow-missing เพื่อทำคลิปตัวอย่าง)")

    BUILD.mkdir(exist_ok=True)
    frames = BUILD / "frames"
    if not frames.exists() or frames.stat().st_mtime < PDF.stat().st_mtime:
        frames.mkdir(exist_ok=True)
        subprocess.run(["pdftoppm", "-scale-to-x", str(W), "-scale-to-y", str(H), "-png", str(PDF), str(frames / "f")],
                       check=True)
    images = sorted(frames.glob("f-*.png"))
    if len(images) != len(slides):
        sys.exit(f"PDF มี {len(images)} หน้า แต่สคริปต์มี {len(slides)} หน้า")

    # pass 1: clean audio at normal speed; speed everything up a little if the total runs over the limit
    tempo = 1.0
    wavs = [None if p["kind"] == "screen" else make_wav(s, p, tempo) for s, p in zip(slides, plans)]
    total = sum(seconds(w) if w else seconds(p["src"]) for w, p in zip(wavs, plans))
    print(f"รวมก่อนปรับ {int(total // 60)}:{total % 60:04.1f}")
    if total > args.limit:
        tempo = total / args.limit
        if tempo > MAX_TEMPO:
            print(f"⚠ ต้องเร่ง {tempo:.3f}× ซึ่งเกิน {MAX_TEMPO}× จะเร่งแค่ {MAX_TEMPO}× คลิปจะยังเกินเวลา")
            tempo = MAX_TEMPO
        print(f"เร่งเสียงทุกหน้า {tempo:.3f}× (ระดับเสียงคนพูดไม่เปลี่ยน)")
        wavs = [None if p["kind"] == "screen" else make_wav(s, p, tempo) for s, p in zip(slides, plans)]

    parts = []
    for s, p, img, wav in zip(slides, plans, images, wavs):
        n = s["n"]
        seg = BUILD / f"seg_{n:02d}.mp4"
        if p["kind"] == "screen":
            run(["-i", p["src"], "-vf", FIT, "-af", CLEAN, *VIDEO, *AUDIO_ENC, seg])
            how = f"screen {p['src'].name}"
        elif p["kind"] == "broll":
            dur = seconds(wav)
            cut = min(p["cut"] / tempo, dur) if p["cut"] else dur
            bdur = seconds(p["broll"]) / tempo
            fc = f"[1:v]setpts=PTS/{tempo:.4f},{FIT},tpad=stop_mode=clone:stop_duration={max(0, cut - bdur) + 1:.2f}," \
                 f"trim=duration={cut:.3f},setpts=PTS-STARTPTS[a]"
            inputs = ["-i", wav, "-i", p["broll"]]
            how = f"voice {p['src'].name} + dashboard {cut:.1f}s"
            if CLIP.exists() and dur - cut > 3:
                rest = dur - cut
                speed = seconds(CLIP) / rest
                fc += f";[2:v]setpts=PTS/{speed:.4f},{FIT},trim=duration={rest:.3f},setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[v]"
                inputs += ["-i", CLIP]
                how += f" + time-lapse {rest:.1f}s"
            else:
                fc = fc.replace("[a]", "[v]")
            run([*inputs, "-filter_complex", fc, "-map", "[v]", "-map", "0:a", *VIDEO, *AUDIO_ENC, "-t", f"{dur:.3f}", seg])
        else:
            dur = seconds(wav)
            run(["-loop", 1, "-framerate", FPS, "-i", img, "-i", wav, "-vf", FIT, "-tune", "stillimage", *VIDEO,
                 *AUDIO_ENC, "-t", f"{dur:.3f}", seg])
            how = f"voice {p['src'].name}" if p["src"] else "SILENT (missing)"
        d = seconds(seg)
        flag = "  ⚠ เกินเป้า" if d > s["target"] + 10 else ""
        print(f"หน้า {n:2d}  {d:6.1f}s (เป้า {s['target']:3d}s)  {how}{flag}")
        parts.append(seg)

    lst = BUILD / "concat.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    run(["-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", "-movflags", "+faststart", OUT])
    total = seconds(OUT)
    print(f"\n-> {OUT}  {int(total // 60)}:{total % 60:04.1f}  {OUT.stat().st_size / 1e6:.0f} MB"
          + ("  ⚠ เกิน 15 นาที" if total > 900 else ""))


if __name__ == "__main__":
    main()

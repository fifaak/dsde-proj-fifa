"""Voice-over recorder: read each slide's script and record it in the browser.

    python3 "docs (ฟีฟ่า)/recorder/server.py"      # then open http://localhost:8765

Reads the script from docs (ฟีฟ่า)/slides/vo_script.md on every page load (edits show up after a refresh) and the
slide images from docs (ฟีฟ่า)/slides.pdf (rendered once with pdftoppm). Each take is saved to recorder/audio/:
slide_NN.<ext> for voice, slide_NN_screen.<ext> for a screen + voice take. A replaced take is kept in audio/old/.
Build the video afterwards with make_video.py. Standard library only; needs pdftoppm and ffprobe on PATH.
"""
import json
import re
import shutil
import subprocess
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
SCRIPT = DOCS / "slides" / "vo_script.md"
PDF = DOCS / "slides.pdf"
SLIDES = HERE / "slides"
AUDIO = HERE / "audio"
PORT = 8765
EXT = {"audio/webm": "webm", "video/webm": "webm", "audio/mp4": "m4a", "video/mp4": "mp4", "audio/ogg": "ogg"}
HEAD = re.compile(r"^## หน้า (\d+) · (.+?)\s+·\s+(.+?)\s+·\s+(\d+):(\d+)\s*$")


def parse_script():
    slides, cur = [], None
    for line in SCRIPT.read_text(encoding="utf-8").splitlines():
        m = HEAD.match(line)
        if m:
            cur = {"n": int(m[1]), "title": m[2].strip(), "speaker": m[3].strip(),
                   "target": int(m[4]) * 60 + int(m[5]), "lines": []}
            slides.append(cur)
        elif line.startswith("## ") or line.strip() == "---":
            cur = None
        elif cur is not None and line.strip():
            cur["lines"].append(line.strip())
    return slides


def duration(p):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return round(float(out), 1)
    except (ValueError, subprocess.SubprocessError, FileNotFoundError):
        return None


def takes(n):
    found = {}
    for kind, pat in (("voice", f"slide_{n:02d}.*"), ("screen", f"slide_{n:02d}_screen.*")):
        files = sorted(AUDIO.glob(pat), key=lambda p: p.stat().st_mtime)
        if files:
            f = files[-1]
            found[kind] = {"file": f.name, "seconds": duration(f), "mtime": int(f.stat().st_mtime)}
    return found


def ensure_slides():
    if not list(SLIDES.glob("s-*.png")) or SLIDES.stat().st_mtime < PDF.stat().st_mtime:
        SLIDES.mkdir(exist_ok=True)
        for old in SLIDES.glob("s-*.png"):
            old.unlink()
        subprocess.run(["pdftoppm", "-scale-to-x", "1600", "-scale-to-y", "900", "-png", str(PDF), str(SLIDES / "s")],
                       check=True)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(HERE), **kw)

    def log_message(self, fmt, *args):
        if "/api/" in self.path:
            super().log_message(fmt, *args)

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        if self.path.startswith("/audio/"):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        if urlparse(self.path).path == "/api/script":
            slides = parse_script()
            for s in slides:
                s["takes"] = takes(s["n"])
                img = sorted(SLIDES.glob(f"s-*{s['n']:02d}.png"))
                s["image"] = f"slides/{img[0].name}" if img else None
            return self.send_json(slides)
        return super().do_GET()

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            n = int(q["n"][0])
            kind = q.get("kind", ["voice"])[0]
            assert kind in ("voice", "screen") and 1 <= n <= 99
        except (KeyError, ValueError, AssertionError):
            return self.send_json({"error": "bad query"}, 400)
        stem = f"slide_{n:02d}" + ("_screen" if kind == "screen" else "")
        AUDIO.mkdir(exist_ok=True)
        old = AUDIO / "old"
        for f in AUDIO.glob(stem + ".*"):                     # keep the previous take
            old.mkdir(exist_ok=True)
            shutil.move(str(f), old / f"{f.stem}_{int(f.stat().st_mtime)}{f.suffix}")
        if u.path == "/api/delete":
            return self.send_json({"ok": True, "takes": takes(n)})
        if u.path != "/api/save":
            return self.send_json({"error": "not found"}, 404)
        ctype = self.headers.get("Content-Type", "audio/webm").split(";")[0].strip()
        size = int(self.headers.get("Content-Length", 0))
        path = AUDIO / f"{stem}.{EXT.get(ctype, 'webm')}"
        with open(path, "wb") as fh:
            left = size
            while left > 0:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                fh.write(chunk)
                left -= len(chunk)
        print(f"saved {path.name}  {size / 1e6:.1f} MB  {time.strftime('%H:%M:%S')}")
        return self.send_json({"ok": True, "takes": takes(n)})


if __name__ == "__main__":
    ensure_slides()
    AUDIO.mkdir(exist_ok=True)
    print(f"Recorder on http://localhost:{PORT}  (script: {SCRIPT.name}, takes -> {AUDIO})")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()

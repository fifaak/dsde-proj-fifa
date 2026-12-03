// Film the dashboard demo for slide 15, timed to the recorded voice-over.
//   (start the dashboard on :8501 first)  node "docs (ฟีฟ่า)/recorder/record_dashboard.mjs" [path-to-chrome]
// Writes recorder/broll/slide_15.mp4. Each step's start time (seconds into the voice take) comes from the
// pauses in audio/slide_15.*; edit STEPS if the take is re-recorded. make_video.py plays this clip under the voice
// and switches to the time-lapse clip at CUT (also read from broll/slide_15.json).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const here = path.dirname(fileURLToPath(import.meta.url));
const chrome = process.argv[2] || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const out = path.join(here, 'broll');
fs.mkdirSync(out, { recursive: true });
const CUT = 53.7;                                   // voice says "สุดท้ายคือคลิปสรุป…" from here
const W = 1600, H = 900;

const browser = await puppeteer.launch({ executablePath: chrome, args: ['--no-sandbox', '--hide-scrollbars'] });
const page = await browser.newPage();
await page.setViewport({ width: W, height: H });
await page.goto('http://localhost:8501', { waitUntil: 'networkidle2', timeout: 90000 });
const idle = async (ms = 400) => {                  // wait for Streamlit to finish a rerun
  await new Promise(r => setTimeout(r, ms));
  await page.waitForFunction(() => !document.querySelector('[data-testid="stStatusWidget"]'), { timeout: 30000 }).catch(() => {});
};
await page.waitForFunction(() => document.querySelectorAll('[data-testid="stMetric"]').length >= 5, { timeout: 90000 });
await page.waitForFunction(() => document.querySelector('.js-plotly-plot'), { timeout: 90000 });
await idle(2500);

// a visible cursor with a click ripple (headless Chrome draws none)
await page.addStyleTag({ content: `
  #fc{position:fixed;z-index:99999;width:26px;height:26px;margin:-4px 0 0 -4px;pointer-events:none;transition:transform .08s}
  #fc.dn{transform:scale(.82)}
  .rp{position:fixed;z-index:99998;width:44px;height:44px;margin:-22px;border-radius:50%;border:3px solid #ffd166;pointer-events:none;animation:rp .6s ease-out forwards}
  @keyframes rp{from{opacity:.9;transform:scale(.3)}to{opacity:0;transform:scale(1.6)}}
  [data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important}` });
await page.evaluate(() => {
  const c = document.createElement('div'); c.id = 'fc';
  c.innerHTML = '<svg viewBox="0 0 24 24" width="26" height="26"><path d="M3 2l7 19 2.5-7.5L20 11z" fill="#fff" stroke="#111" stroke-width="1.5" stroke-linejoin="round"/></svg>';
  document.body.appendChild(c);
  addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
  addEventListener('mousedown', e => { c.classList.add('dn'); const r = document.createElement('div'); r.className = 'rp';
    r.style.left = e.clientX + 'px'; r.style.top = e.clientY + 'px'; document.body.appendChild(r); setTimeout(() => r.remove(), 700); }, true);
  addEventListener('mouseup', () => c.classList.remove('dn'), true);
});

let mx = W * 0.6, my = H * 0.5;
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function glide(x, y, ms = 700) {               // smooth mouse move
  const n = Math.max(8, Math.round(ms / 16)), x0 = mx, y0 = my;
  for (let k = 1; k <= n; k++) {
    const t = k / n, e = t < .5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
    await page.mouse.move(x0 + (x - x0) * e, y0 + (y - y0) * e); await sleep(ms / n);
  }
  mx = x; my = y;
}
async function box(sel, text) {
  const h = await page.evaluateHandle((sel, text) => [...document.querySelectorAll(sel)]
    .find(e => !text || e.textContent.includes(text)), sel, text);
  const el = h.asElement(); if (!el) throw new Error(`not found: ${sel} ${text || ''}`);
  await el.scrollIntoView(); await sleep(150);
  return el.boundingBox();
}
async function clickOn(sel, text, ms = 700) {
  const b = await box(sel, text);
  await glide(b.x + b.width / 2, b.y + b.height / 2, ms);
  await page.mouse.down(); await sleep(90); await page.mouse.up();
}
async function scrollTo(y, ms = 900) {               // smooth scroll of Streamlit's main pane
  await page.evaluate(async (y, ms) => {
    const m = document.querySelector('[data-testid="stMain"]') || document.scrollingElement;
    const y0 = m.scrollTop, t0 = performance.now();
    await new Promise(done => { (function f(now) { const t = Math.min(1, (now - t0) / ms);
      m.scrollTop = y0 + (y - y0) * (1 - (1 - t) ** 3); t < 1 ? requestAnimationFrame(f) : done(); })(t0); });
  }, y, ms);
}
const topOf = (sel, text) => page.evaluate((sel, text) => {
  const m = document.querySelector('[data-testid="stMain"]') || document.scrollingElement;
  const e = [...document.querySelectorAll(sel)].find(e => !text || e.textContent.includes(text));
  return e.getBoundingClientRect().top + m.scrollTop - 20;
}, sel, text);

await page.mouse.move(mx, my);
// CDP screencast with real timestamps (puppeteer's page.screencast drops time while Streamlit reruns)
const framesDir = path.join(out, 'frames_15');
fs.rmSync(framesDir, { recursive: true, force: true }); fs.mkdirSync(framesDir);
const cdp = await page.createCDPSession();
const frames = [];
cdp.on('Page.screencastFrame', ({ data, metadata, sessionId }) => {
  const f = path.join(framesDir, `${String(frames.length).padStart(5, '0')}.jpg`);
  fs.writeFileSync(f, Buffer.from(data, 'base64')); frames.push([f, metadata.timestamp]);
  cdp.send('Page.screencastFrameAck', { sessionId }).catch(() => {});
});
await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 90, maxWidth: W, maxHeight: H, everyNthFrame: 1 });
const t0 = Date.now();
const wall0 = t0 / 1000;
const at = async s => { const w = t0 + s * 1000 - Date.now(); if (w > 0) await sleep(w); };
const log = s => console.log(((Date.now() - t0) / 1000).toFixed(1).padStart(5), s);

// 0.0  intro: "ต่อไปเป็น dashboard ที่เต้ทำ…"
await glide(W * 0.45, H * 0.16, 1500); log('title');
// 7.5  KPI row
await at(7.5);
const kpis = await page.$$('[data-testid="stMetric"]');
for (const k of [0, 2, 3]) { const b = await kpis[k].boundingBox(); await glide(b.x + b.width * 0.4, b.y + b.height * 0.7, 900); await sleep(2300); }
log('kpis');
// 19.6 map: drag the time slider to the evening window, then step 10 min at a time
await at(19.3);
await scrollTo(await topOf('h3', 'แผนที่การพบรถบรรทุก'), 1000);
await sleep(300);
const MS = '[data-testid="stMain"] [data-testid="stSlider"]';
const thumb = await box(`${MS} [role="group"] div[style*="position: absolute"]`);
const track = await page.evaluate(ms => { const r = document.querySelector(`${ms} [role="group"] > div[data-orientation]`).getBoundingClientRect(); return { x: r.x, w: r.width }; }, MS);
await glide(thumb.x + thumb.width / 2, thumb.y + thumb.height / 2, 700);
await page.mouse.down();
const target = track.x + track.w * 0.72;
for (let k = 1; k <= 40; k++) { mx = thumb.x + (target - thumb.x) * k / 40; await page.mouse.move(mx, my); await sleep(45); }
await page.mouse.up(); log('slider dragged');
await page.focus(`${MS} input[type=range]`);
await idle(600);
for (const k of [1, 2, 3, 4]) { await at(25 + k * 1.7); await page.keyboard.press('ArrowRight'); await idle(150); }
log('stepped');
// 33.9 filters in the sidebar
await at(33.6);
await clickOn('[data-testid="stSidebar"] label', 'วันทำงาน', 800); log('weekday');
await idle(500);
await at(36.6);
await clickOn('[data-testid="stSidebar"] label', 'ในเขตห้าม', 700); log('zone');
await idle(500);
await at(39.0);
await clickOn('[data-testid="stSidebar"] label', 'ทุกวัน', 700); log('all days');
// 41.7 charts tab
await at(41.4);
await scrollTo(await topOf('[role="tablist"]'), 700);
await clickOn('[data-testid="stTab"]', 'กราฟ', 600); log('charts tab');
await idle(800);
await at(44.5);
await glide(W * 0.55, H * 0.6, 600);
await scrollTo((await topOf('h3', 'กล้อง × ชั่วโมง')) - 120, 1500); log('heatmap');
// 48.8 camera images tab
await at(48.4);
await scrollTo(await topOf('[role="tablist"]'), 600);
await clickOn('[data-testid="stTab"]', 'ภาพจากกล้อง', 600); log('images tab');
await idle(1200);
await at(50.5);
await scrollTo((await topOf('[role="tablist"]')) + 260, 1600);
await at(CUT + 0.8);
await cdp.send('Page.stopScreencast');
const wallEnd = Date.now() / 1000;
await browser.close();
// concat list: each frame lasts until the next one; first frame stretched back to t0
const lines = [];
frames.forEach(([f, ts], k) => {
  const start = k === 0 ? wall0 : ts, end = k + 1 < frames.length ? frames[k + 1][1] : wallEnd;
  lines.push(`file '${f}'`, `duration ${Math.max(0.001, end - start).toFixed(4)}`);
});
lines.push(`file '${frames.at(-1)[0]}'`);
fs.writeFileSync(path.join(framesDir, 'list.txt'), lines.join('\n') + '\n');
const { execFileSync } = await import('node:child_process');
execFileSync('ffmpeg', ['-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', path.join(framesDir, 'list.txt'),
  '-vf', 'fps=30,format=yuv420p', '-c:v', 'libx264', '-crf', '16', '-preset', 'fast', path.join(out, 'slide_15.mp4')]);
fs.rmSync(framesDir, { recursive: true, force: true });
fs.rmSync(path.join(out, 'slide_15.webm'), { force: true });
fs.writeFileSync(path.join(out, 'slide_15.json'), JSON.stringify({ cut: CUT, note: 'seconds into the raw voice take; time-lapse from here' }));
log(`done -> ${path.join(out, 'slide_15.mp4')} (${frames.length} frames)`);

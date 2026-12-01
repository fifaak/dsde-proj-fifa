// Print slides.html to slides.pdf (one 1920x1080 page per slide).
// Needs Node and puppeteer-core, plus a local Chrome:
//   npm i puppeteer-core@23
//   node "docs (ฟีฟ่า)/slides/build_pdf.mjs" [path-to-chrome]
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
import puppeteer from 'puppeteer-core';

const here = path.dirname(fileURLToPath(import.meta.url));
const chrome = process.argv[2] || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const browser = await puppeteer.launch({ executablePath: chrome, args: ['--no-sandbox'] });
const page = await browser.newPage();
await page.setViewport({ width: 1920, height: 1080 });
await page.goto(pathToFileURL(path.join(here, 'slides.html')).href, { waitUntil: 'networkidle0', timeout: 60000 });
await page.waitForFunction(() => document.querySelectorAll('.katex').length > 0, { timeout: 30000 });  // KaTeX done
await page.evaluate(() => document.fonts.ready);
await page.addStyleTag({ content: 'body{background:#fff}.s{margin:0!important}' });
await page.pdf({ path: path.join(here, '..', 'slides.pdf'), width: '1920px', height: '1080px', printBackground: true });
await browser.close();
console.log('wrote', path.join(here, '..', 'slides.pdf'));

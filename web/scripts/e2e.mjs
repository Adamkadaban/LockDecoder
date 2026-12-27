// End-to-end check of photos in the built app (headless Chromium). Prints, per photo, the shown key
// type, code, confidence line and whether the stamped code was matched.
// usage: [OUT=dir] [WIDTH=1280] [SIDE=photo] [TYPE=KW1] node scripts/e2e.mjs URL PHOTO [PHOTO ...]
// (OUT: save a full-page screenshot per photo; TYPE: then choose this key type and print its reading too)
import { chromium } from 'playwright';

const [url, ...photos] = process.argv.slice(2);
const browser = await chromium.launch();
const width = Number(process.env.WIDTH ?? 1280);
const mobile = width < 600;
const page = await browser.newPage({ viewport: { width, height: mobile ? 844 : 900 }, deviceScaleFactor: mobile ? 2 : 1 });
const errors = [];
const readout = () => page.evaluate(() => ({
  kind: (document.querySelector('.kind select')?.selectedOptions[0] ?? document.querySelector('.kind'))?.textContent?.trim() ?? '',
  code: [...document.querySelectorAll('.code .digit')].map((d) => d.textContent).join(''),
  verdict: document.querySelector('.verdict')?.textContent?.trim() ?? document.querySelector('.problem h1')?.textContent ?? '',
  stamped: [...document.querySelectorAll('.readout .note')].some((n) => n.textContent?.includes('stamped')),
}));
page.on('pageerror', (e) => errors.push(e.message));
await page.goto(url);
await page.waitForSelector('.status[data-ready="true"]', { state: 'attached', timeout: 300000 });
// Let the optional stamp reader finish loading before the first photo.
await page.waitForTimeout(8000);
for (const photo of photos) {
  const t0 = Date.now();
  await page.setInputFiles('input[type=file]:not([capture])', photo);
  await page.waitForSelector('.code, .problem', { timeout: 300000 });
  const r = await readout();
  if (process.env.SIDE) {  // add a photo of the other side, then wait for the comparison note
    const chooser = page.waitForEvent('filechooser');
    await page.locator('button', { hasText: 'Add a photo of the other side' }).click();
    await (await chooser).setFiles(process.env.SIDE);
    await page.waitForSelector('#comparison', { timeout: 300000 });
  }
  if (process.env.OUT) { await page.waitForTimeout(600); await page.screenshot({ path: `${process.env.OUT}/${photo.split('/').pop()}.${width}.png`, fullPage: true }); }
  console.log(`${photo.split('/').pop()}\t${((Date.now() - t0) / 1000).toFixed(1)}s\t${r.kind}\t${r.code}\t${r.verdict}\t${r.stamped ? 'STAMP' : ''}`);
  if (process.env.TYPE && r.code) {
    await page.locator('.kind select').selectOption(process.env.TYPE);
    await page.waitForSelector('.result[aria-busy="false"]', { timeout: 300000 });
    const g = await readout();
    console.log(`\t\t${g.kind}\t${g.code}\t${g.verdict}\t${g.stamped ? 'STAMP' : ''}`);
  }
}
if (errors.length) console.log('page errors:', errors.slice(0, 5).join(' | '));
await browser.close();

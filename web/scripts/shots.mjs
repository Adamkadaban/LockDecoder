// Capture UI states for design review.
import { chromium } from 'playwright';
import { mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
const root = new URL('../..', import.meta.url).pathname;
const outDir = process.env.OUT ?? `${tmpdir()}/ui`;
mkdirSync(outDir, { recursive: true });
const url = process.env.URL ?? 'http://localhost:5180/';
const cases = [
  ['keynet', `${root}data/keynet/png/029_reverse.png`],
  ['nokey', `${root}data/assets/tex/` + (process.argv[2] ?? 'aerial_asphalt_01_diff.jpg')],
];
const browser = await chromium.launch();
for (const [vw, vh, tag, mobile] of [[1360, 900, 'desktop', false], [390, 844, 'mobile', true]]) {
  const ctx = await browser.newContext({ viewport: { width: vw, height: vh }, deviceScaleFactor: mobile ? 2 : 1, isMobile: mobile, hasTouch: mobile });
  const page = await ctx.newPage();
  await page.goto(url);
  await page.waitForTimeout(2400); // the figure draws itself in for about 2 s
  await page.screenshot({ path: `${outDir}/${tag}_0_empty.png`, fullPage: true });
  await page.waitForSelector('.status[data-ready="true"]', { state: 'attached', timeout: 300000 });
  await page.waitForTimeout(300);
  for (const [name, file] of cases) {
    await page.setInputFiles('input[type=file]:not([capture])', file);
    await page.waitForTimeout(150);
    if (name === 'pxl') await page.screenshot({ path: `${outDir}/${tag}_1_working.png` });
    await page.waitForSelector('.code, .problem', { timeout: 300000 });
    if (name === 'pxl') { await page.click('.cut >> nth=2'); await page.waitForTimeout(400); await page.screenshot({ path: `${outDir}/${tag}_3_editing.png`, fullPage: true }); await page.click('.step.ghost >> nth=0'); await page.click('text=Photo'); }
    await page.waitForTimeout(900);
    await page.screenshot({ path: `${outDir}/${tag}_2_${name}.png`, fullPage: true });
    const code = await page.evaluate(() => document.querySelector('.code')?.textContent?.replace(/[▲▼\s]/g, '') ?? 'none');
    console.log(tag, name, code);
  }
  await ctx.close();
}
await browser.close();

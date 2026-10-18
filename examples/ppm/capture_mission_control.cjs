/* Capture the offline Python-generated viewer as 16:9 presentation media.
 * Requires the Playwright Chromium browser. The recorded handoff data is
 * already embedded in the HTML; this script performs no inference or fetches.
 */
const { chromium } = require('playwright');
const { pathToFileURL } = require('url');
const fs = require('fs');
const path = require('path');

async function main() {
  if (!process.argv[2] || !process.argv[3]) throw new Error('Usage: node capture_mission_control.cjs PAGE.html OUTPUT_DIR');
  const html = path.resolve(process.argv[2]);
  const output = path.resolve(process.argv[3]);
  if (!fs.existsSync(html)) throw new Error('HTML page does not exist: ' + html);
  fs.mkdirSync(output, { recursive: true });
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROME_PATH || chromium.executablePath(),
  });
  const context = await browser.newContext({
    viewport: { width: 1920, height: 1080 },
    deviceScaleFactor: 1,
    recordVideo: { dir: output, size: { width: 1920, height: 1080 } },
  });
  const page = await context.newPage();
  const failures = [];
  page.on('pageerror', error => failures.push(error.message));
  await page.goto(pathToFileURL(html).href + '?slide=1', { waitUntil: 'load' });
  await page.waitForSelector('#steps button:nth-child(14)', { state: 'attached' });
  for (let step = 0; step < 14; step++) {
    await page.waitForTimeout(1300);
    if (step === 8) {
      const exchange = await page.evaluate(() => ({
        walkers: document.querySelectorAll('#walker-layer .walker').length,
        packetVisible: document.getElementById('packet').style.display !== 'none',
        status: document.getElementById('motion-status').textContent,
      }));
      if (exchange.walkers < 2 || !exchange.packetVisible || !exchange.status.includes('Passing')) {
        throw new Error('The agent-to-agent exchange did not animate: ' + JSON.stringify(exchange));
      }
      await page.screenshot({ path: path.join(output, 'mission-control-poster.png') });
    }
    await page.waitForTimeout(1400);
    if (step < 13) await page.evaluate(() => document.getElementById('next').click());
  }
  const video = page.video();
  await context.close();
  const rawVideo = await video.path();
  await video.saveAs(path.join(output, 'mission-control.webm'));
  await browser.close();
  if (rawVideo !== path.join(output, 'mission-control.webm')) fs.rmSync(rawVideo, { force: true });
  if (failures.length) throw new Error('Viewer JavaScript failed: ' + failures.join('; '));
  console.log('Captured 1920x1080 poster and 14-step video in ' + output);
}

main().catch(error => { console.error(error); process.exit(1); });

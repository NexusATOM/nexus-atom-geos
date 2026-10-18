/* Capture the offline cinematic handoff story as PowerPoint media.
 * Requires Playwright and an installed Chrome/Chromium browser. No network,
 * inference, or source-code generation occurs during capture.
 */
const { chromium } = require('playwright');
const { pathToFileURL } = require('url');
const fs = require('fs');
const path = require('path');

async function main() {
  if (!process.argv[2] || !process.argv[3]) throw new Error('Usage: node capture_mission_story.cjs PAGE.html OUTPUT_DIR');
  const html = path.resolve(process.argv[2]);
  const output = path.resolve(process.argv[3]);
  if (!fs.existsSync(html)) throw new Error('HTML page does not exist: ' + html);
  fs.mkdirSync(output, { recursive: true });
  const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_PATH || chromium.executablePath() });
  const context = await browser.newContext({
    viewport: { width: 1920, height: 1080 },
    deviceScaleFactor: 1,
    recordVideo: { dir: output, size: { width: 1920, height: 1080 } },
  });
  const page = await context.newPage();
  const failures = [];
  page.on('pageerror', error => failures.push(error.message));
  await page.goto(pathToFileURL(html).href + '?slide=1', { waitUntil: 'load' });
  await page.waitForSelector('#timeline button:nth-child(14)', { state: 'attached' });
  for (let step = 0; step < 14; step++) {
    await page.waitForTimeout(1950);
    const state = await page.evaluate(() => ({
      phase: document.getElementById('scene-phase').textContent,
      cast: [...document.querySelectorAll('.actor-title strong')].map(actor => actor.textContent),
      exchange: document.getElementById('scene').classList.contains('exchange'),
    }));
    if (!state.exchange || !state.phase.includes('Evidence') || state.cast.length < 2) {
      throw new Error('Cinematic handoff did not reach the evidence exchange: ' + JSON.stringify(state));
    }
    if (step === 8) {
      if (!state.cast.includes('Performance Agent') || !state.cast.includes('Acceleration Agent')) {
        throw new Error('The acceleration scene did not credit both GEOS agents');
      }
      await page.screenshot({ path: path.join(output, 'mission-story-poster.png') });
    }
    await page.waitForTimeout(2450);
    if (step < 13) await page.evaluate(() => document.getElementById('next').click());
  }
  const video = page.video();
  await context.close();
  const raw = await video.path();
  const saved = path.join(output, 'mission-story.webm');
  await video.saveAs(saved);
  await browser.close();
  if (raw !== saved) fs.rmSync(raw, { force: true });
  if (failures.length) throw new Error('Story viewer JavaScript failed: ' + failures.join('; '));
  console.log('Captured 1920x1080 poster and 14-step cinematic replay in ' + output);
}

main().catch(error => { console.error(error); process.exit(1); });

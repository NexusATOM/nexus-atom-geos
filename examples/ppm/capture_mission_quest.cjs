/* Capture the offline pixel-crew replay as 16:9 PowerPoint media.
 * The source HTML contains verified handoff data; no network or inference runs.
 */
const { chromium } = require('playwright');
const { pathToFileURL } = require('url');
const fs = require('fs');
const path = require('path');

async function main() {
  if (!process.argv[2] || !process.argv[3]) throw new Error('Usage: node capture_mission_quest.cjs PAGE.html OUTPUT_DIR');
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
    await page.waitForTimeout(1850);
    const state = await page.evaluate(() => {
      const actors = [...document.querySelectorAll('#actors .actor')];
      return {
        count: actors.length,
        visible: actors.every(actor => actor.getBoundingClientRect().width > 0),
        names: actors.map(actor => actor.querySelector('.name').textContent),
        phase: document.getElementById('phase').textContent,
        packets: [...document.querySelectorAll('#packets > g')].filter(packet => packet.style.display !== 'none').length,
      };
    });
    if (state.count !== 10 || !state.visible || !state.phase.includes('Evidence') || !state.packets) {
      throw new Error('Persistent-cast exchange failed at step ' + (step + 1) + ': ' + JSON.stringify(state));
    }
    if (step === 8) {
      if (!state.names.includes('Performance Agent') || !state.names.includes('Acceleration Agent')) {
        throw new Error('Acceleration handoff lost its named agents');
      }
      await page.screenshot({ path: path.join(output, 'mission-quest-poster.png') });
    }
    await page.waitForTimeout(2550);
    if (step < 13) await page.evaluate(() => document.getElementById('next').click());
  }
  const video = page.video();
  await context.close();
  const raw = await video.path();
  const saved = path.join(output, 'mission-quest.webm');
  await video.saveAs(saved);
  await browser.close();
  if (raw !== saved) fs.rmSync(raw, { force: true });
  if (failures.length) throw new Error('Quest viewer JavaScript failed: ' + failures.join('; '));
  console.log('Captured 1920x1080 persistent-cast quest poster and video in ' + output);
}

main().catch(error => { console.error(error); process.exit(1); });

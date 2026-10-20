/* Render the original quest animation directly to a high-quality 1440p MP4.
 * PNG frames avoid the lossy Playwright WebM intermediate used by the slide export.
 * Usage: FFMPEG_PATH=/path/to/ffmpeg node capture_mission_quest_youtube.cjs PAGE.html OUTPUT.mp4
 */
const { chromium } = require('playwright');
const { pathToFileURL } = require('url');
const { spawn } = require('child_process');
const fs = require('fs');
const path = require('path');
const { once } = require('events');

async function main() {
  if (!process.argv[2] || !process.argv[3]) {
    throw new Error('Usage: capture_mission_quest_youtube.cjs PAGE.html OUTPUT.mp4');
  }
  const html = path.resolve(process.argv[2]);
  const output = path.resolve(process.argv[3]);
  if (!fs.existsSync(html)) throw new Error('HTML page does not exist: ' + html);
  if (!process.env.FFMPEG_PATH) throw new Error('Set FFMPEG_PATH to a full FFmpeg build');
  fs.mkdirSync(path.dirname(output), { recursive: true });
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROME_PATH || chromium.executablePath(),
  });
  const page = await browser.newPage({
    viewport: { width: 1920, height: 1080 },
    deviceScaleFactor: 4 / 3,
    reducedMotion: 'no-preference',
  });
  const failures = [];
  page.on('pageerror', error => failures.push(error.message));
  await page.clock.install();
  await page.goto(pathToFileURL(html).href + '?slide=1', { waitUntil: 'load' });
  await page.waitForSelector('#timeline button:nth-child(14)', { state: 'attached' });

  const fps = 24;
  const framesPerStep = 106; // 4.417 seconds, longer than the 3.9-second handoff.
  const ffmpeg = spawn(process.env.FFMPEG_PATH, [
    '-hide_banner', '-loglevel', 'error', '-y',
    '-f', 'image2pipe', '-framerate', String(fps), '-vcodec', 'png', '-i', 'pipe:0',
    '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '16',
    '-pix_fmt', 'yuv420p', '-color_primaries', 'bt709', '-color_trc', 'bt709',
    '-colorspace', 'bt709', '-movflags', '+faststart', output,
  ], { stdio: ['pipe', 'ignore', 'pipe'] });
  let ffmpegLog = '';
  ffmpeg.stderr.on('data', chunk => { ffmpegLog += chunk.toString(); });
  try {
    for (let step = 0; step < 14; step++) {
      if (step) await page.evaluate(() => document.getElementById('next').click());
      for (let frame = 0; frame < framesPerStep; frame++) {
        await page.clock.runFor(1000 / fps);
        const png = await page.screenshot({ type: 'png' });
        if (!ffmpeg.stdin.write(png)) await once(ffmpeg.stdin, 'drain');
      }
      console.log(`Rendered handoff ${step + 1}/14`);
    }
    ffmpeg.stdin.end();
    const [exitCode] = await once(ffmpeg, 'close');
    if (exitCode !== 0) throw new Error(`FFmpeg exited ${exitCode}: ${ffmpegLog}`);
    if (failures.length) throw new Error('Viewer JavaScript failed: ' + failures.join('; '));
  } finally {
    await browser.close();
  }
  console.log(`Saved ${output} (2560x1440, ${fps} fps, ${14 * framesPerStep} frames)`);
}

main().catch(error => { console.error(error); process.exit(1); });

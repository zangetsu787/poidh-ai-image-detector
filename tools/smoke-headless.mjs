// Headless smoke test: load the built extension in a persistent headless Chrome,
// open the test page, wait for inference, and read the score badges back.
import { chromium } from 'playwright-core';
import path from 'node:path';

const extPath = path.resolve('dist');
const testPage = 'file:///' + path.resolve('eval/test-page.html').replace(/\\/g, '/');

const ctx = await chromium.launchPersistentContext('', {
  channel: 'chrome',
  headless: true,
  ignoreDefaultArgs: ['--disable-extensions'],
  args: [
    `--disable-extensions-except=${extPath}`,
    `--load-extension=${extPath}`,
  ],
});

const page = await ctx.newPage();
await page.goto(testPage);
await page.waitForTimeout(6000); // allow SW boot + ORT wasm init + 3 inferences

const badges = await page.evaluate(() => {
  const els = Array.from(document.querySelectorAll('[data-poidh-badge]'));
  return els.map((el) => ({
    text: (el.textContent || '').trim().slice(0, 80),
  }));
});
const imgCount = await page.evaluate(() => document.images.length);
const sws = ctx.serviceWorkers();
const swCount = sws.length;
const pageErrors = [];
page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') pageErrors.push(m.text().slice(0, 140)); });
await page.waitForTimeout(3000); // extra time for late badges

console.log('IMG_COUNT', imgCount);
console.log('EXTENSION_SW_COUNT', swCount);
console.log('BADGES', JSON.stringify(badges, null, 2));
if (pageErrors.length) console.log('PAGE_CONSOLE_ISSUES', JSON.stringify(pageErrors, null, 2));
await ctx.close();
if (!badges.length) { console.error('SMOKE FAIL: no badges rendered'); process.exit(1); }
console.log('SMOKE PASS');

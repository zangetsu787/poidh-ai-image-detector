// Smoke test v2: launch Chrome directly (--headless=new + --load-extension),
// connect via CDP, drive the test page, read badges back.
import { chromium } from 'playwright-core';
import { spawn } from 'node:child_process';
import path from 'node:path';
import fs from 'node:fs';
import http from 'node:http';

const extPath = path.resolve('dist');
const port = 9333;
const profile = path.resolve('tools/.smoke-profile');
const chrome = 'G:/poidh-ai-image-detector/tools/ctf/chrome-win64/chrome.exe';
// Chrome for Testing is REQUIRED: stable Google Chrome ignores
// --load-extension / --disable-extensions-except (extension_service.cc warns
// and drops them). CfT is Chromium-based and honors both.
const evalDir = path.resolve('eval');
const webPort = 8123;

fs.rmSync(profile, { recursive: true, force: true });

// static server for the test page (<all_urls> does not match file:// without
// explicit file-access grant)
const server = http.createServer((req, res) => {
  const p = path.join(evalDir, req.url === '/' ? 'test-page.html' : req.url);
  if (!fs.existsSync(p)) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': p.endsWith('.html') ? 'text/html' : 'image/png' });
  res.end(fs.readFileSync(p));
});
server.listen(webPort, '127.0.0.1');
const testPage = `http://127.0.0.1:${webPort}/test-page.html`;

const proc = spawn(chrome, [
  '--headless=new',
  `--remote-debugging-port=${port}`,
  `--user-data-dir=${profile}`,
  `--disable-extensions-except=${extPath}`,
  `--load-extension=${extPath}`,
  'about:blank',
], { stdio: 'ignore' });

// wait for CDP
let ok = false;
for (let i = 0; i < 40; i++) {
  await new Promise((r) => setTimeout(r, 500));
  try { const r = await fetch(`http://127.0.0.1:${port}/json/version`); if (r.ok) { ok = true; break; } } catch {}
}
if (!ok) { console.error('SMOKE FAIL: CDP never came up'); proc.kill(); process.exit(1); }

const browser = await chromium.connectOverCDP(`http://127.0.0.1:${port}`);
const ctx = browser.contexts()[0];
const page = await ctx.newPage();
const pageErrors = [];
page.on('console', (m) => { pageErrors.push(`[${m.type()}] ${m.text().slice(0, 160)}`); });

// diagnostic: what targets exist? (extension SW would show chrome-extension://)
const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
console.log('CDP_TARGETS', JSON.stringify(targets.map((t) => ({ type: t.type, url: (t.url || '').slice(0, 80) })), null, 2));

// attach to any extension service-worker target and collect its console
const swLogs = [];
const swSockets = [];
for (const t of targets) {
  if (t.type === 'service_worker' && t.url.includes('/background.js')) {
    const ws = new WebSocket(t.webSocketDebuggerUrl);
    swSockets.push(ws);
    await new Promise((r) => (ws.onopen = r));
    ws.send(JSON.stringify({ id: 1, method: 'Runtime.enable' }));
    ws.send(JSON.stringify({ id: 2, method: 'Console.enable' }));
    ws.send(JSON.stringify({ id: 3, method: 'Log.enable' }));
    ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.method === 'Runtime.consoleAPICalled') {
        const txt = m.params.args.map((a) => a.value ?? a.description ?? '').join(' ');
        swLogs.push(`[console.${m.params.type}] ${txt.slice(0, 200)}`);
      } else if (m.method === 'Runtime.exceptionThrown') {
        swLogs.push(`[exception] ${(m.params.exceptionDetails?.text || '').slice(0, 200)}`);
      } else if (m.method === 'Log.entryAdded') {
        swLogs.push(`[log.${m.params.entry.level}] ${m.params.entry.text.slice(0, 200)}`);
      }
    };
  }
}

await page.goto(testPage);
await page.waitForTimeout(8000); // SW boot + ORT wasm + inference

// wait until badges settle (wrappers contain the badge span; count wrappers:
// elements carrying the badge attr that wrap an <img> or the bg element)
let badges = [];
for (let i = 0; i < 20; i++) {
  await page.waitForTimeout(750);
  badges = await page.evaluate(() =>
    Array.from(document.querySelectorAll('[data-poidh-badge]'))
      .filter((el) => el.querySelector('[data-poidh-badge]') !== null) // wrappers contain the badge span
      .map((el) => (el.textContent || '').trim().slice(0, 40))
      .filter((t) => t.length > 0)
  );
  if (badges.length >= 3) break;
}

// bare-<img> dynamic injection proof (MutationObserver must catch the node itself)
// NOTE: must use a src that is NOT already in lastSent (cooldown would
// legitimately suppress it — the page's other images use these data URIs).
const { solidPng } = await import('../eval/make-samples.mjs');
const freshSrc = 'data:image/png;base64,' + solidPng(60, 60, [200, 40, 40, 255]).toString('base64');
await page.evaluate((src) => {
  const img = document.createElement('img');
  img.src = src;
  img.width = 80; img.height = 80; img.id = 'bare-injected';
  document.body.appendChild(img);
}, freshSrc);
let bareCount = 0;
for (let i = 0; i < 15; i++) {
  await page.waitForTimeout(750);
  bareCount = await page.evaluate(() => {
    const el = document.getElementById('bare-injected');
    return el && el.closest('[data-poidh-badge]') ? 1 : 0;
  });
  if (bareCount) break;
}
console.log('BARE_IMG_BADGED', bareCount ? 'YES' : 'NO');
const badgeDom = await page.evaluate(() =>
  Array.from(document.querySelectorAll('[data-poidh-badge]')).map((el) => ({
    tag: el.tagName,
    parent: el.parentElement?.tagName ?? null,
    text: (el.textContent || '').trim().slice(0, 20),
    children: el.children.length,
  }))
);
console.log('BADGE_DOM', JSON.stringify(badgeDom, null, 2));

const imgCount = await page.evaluate(() => document.images.length);
console.log('IMG_COUNT', imgCount);
console.log('BADGES', JSON.stringify(badges, null, 2));
console.log('SW_CONSOLE', JSON.stringify(swLogs, null, 2));
if (pageErrors.length) console.log('PAGE_CONSOLE_ERRORS', JSON.stringify(pageErrors, null, 2));

await browser.close();
proc.kill();
server.close();
for (const ws of swSockets) ws.close();

if (!badges.length || !bareCount) { console.error('SMOKE FAIL: badges missing or bare-img injection not caught'); process.exit(1); }
console.log('SMOKE PASS');

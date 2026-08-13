// eval/lib/launch.js
// Chrome-for-Testing launch + CDP connect helpers.
// Pattern copied from tools/smoke-cdp.mjs (proven working): spawn CfT with
//   --headless=new --remote-debugging-port --user-data-dir
//   --disable-extensions-except --load-extension
// poll http://127.0.0.1:<port>/json/version until CDP is up, then
// chromium.connectOverCDP and use browser.contexts()[0].
import { chromium } from 'playwright-core';
import { spawn } from 'node:child_process';
import path from 'node:path';
import fs from 'node:fs';

// READ-ONLY pin for this repo (do not modify the binary).
export const DEFAULT_CHROME =
  'G:/poidh-ai-image-detector/tools/ctf/chrome-win64/chrome.exe';
export const DEFAULT_EXT = path.resolve('dist');

// Poll the CDP /json/version endpoint until Chrome answers.
export async function waitForCDP(port, { timeoutMs = 30000, intervalMs = 500 } = {}) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    try {
      const r = await fetch(`http://127.0.0.1:${port}/json/version`);
      if (r.ok) return true;
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  return false;
}

// Spawn CfT with the built extension loaded, wait for CDP, connect.
// Returns { proc, browser, port }. Caller must proc.kill() + browser.close().
export async function launchChrome({
  chromePath = DEFAULT_CHROME,
  extPath = DEFAULT_EXT,
  debuggingPort = 9333,
  userDataDir = path.resolve('eval/.profile'),
  extraArgs = [],
} = {}) {
  fs.rmSync(userDataDir, { recursive: true, force: true });

  const proc = spawn(
    chromePath,
    [
      '--headless=new',
      `--remote-debugging-port=${debuggingPort}`,
      `--user-data-dir=${userDataDir}`,
      `--disable-extensions-except=${extPath}`,
      `--load-extension=${extPath}`,
      'about:blank',
      ...extraArgs,
    ],
    { stdio: 'ignore' }
  );

  const up = await waitForCDP(debuggingPort);
  if (!up) {
    proc.kill();
    throw new Error(`CDP never came up on port ${debuggingPort}`);
  }

  const browser = await chromium.connectOverCDP(`http://127.0.0.1:${debuggingPort}`);
  return { proc, browser, port: debuggingPort };
}

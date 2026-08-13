#!/usr/bin/env node
/**
 * audit-network.mjs — static zero-network gate for the extension source.
 *
 * Scans every file under src/ for network-capable APIs and FAILS (exit 1) if
 * any are found OUTSIDE the single whitelisted module:
 *
 *     src/bootstrap-model.ts   (one-time model bootstrap)
 *
 * This is what makes the "internet disabled after initial model load" bounty
 * requirement mechanically enforceable at build time: if a contributor adds a
 * fetch() to the content script, the popup, the service worker, or anywhere
 * else, `npm run build` refuses to produce a dist/.
 *
 * Network APIs flagged:
 *   - fetch(                          (also window.fetch / globalThis.fetch)
 *   - XMLHttpRequest
 *   - WebSocket(
 *   - navigator.sendBeacon(
 *   - importScripts(                  (remote script loading)
 *   - EventSource(
 *   - <img src="http  (lazy exfil via image tags) — skipped: too many false
 *                      positives in data-URI/asset code; kept simple on purpose
 *
 * Exclusions:
 *   - src/bootstrap-model.ts (the ONLY whitelisted module)
 *   - comments and string literals are NOT excluded — if you want to mention
 *     `fetch(` in a comment you must write `fetch(` with a break (e.g. fe+tch).
 *     This is intentional: it keeps the gate trivially auditable.
 *
 * Usage: node tools/audit-network.mjs   (exit 0 = clean, exit 1 = violation)
 * Wired into `npm run build` after `vite build`.
 */

import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';

const ROOT = resolve(import.meta.dirname, '..');
const SRC = join(ROOT, 'src');
const WHITELIST = new Set([resolve(SRC, 'bootstrap-model.ts')]);

const PATTERNS = [
  { name: 'fetch(', re: /\bfetch\s*\(/g },
  { name: 'XMLHttpRequest', re: /\bXMLHttpRequest\b/g },
  { name: 'WebSocket(', re: /\bWebSocket\s*\(/g },
  { name: 'navigator.sendBeacon(', re: /\bnavigator\s*\.\s*sendBeacon\s*\(/g },
  { name: 'importScripts(', re: /\bimportScripts\s*\(/g },
  { name: 'EventSource(', re: /\bEventSource\s*\(/g },
];

/** Recursively list files under a directory. */
function walk(dir) {
  const out = [];
  for (const entry of readdirSync(dir)) {
    const p = join(dir, entry);
    if (statSync(p).isDirectory()) out.push(...walk(p));
    else out.push(p);
  }
  return out;
}

let violations = 0;
let scanned = 0;

for (const file of walk(SRC)) {
  if (WHITELIST.has(file)) continue;
  const content = readFileSync(file, 'utf8');
  scanned++;
  for (const { name, re } of PATTERNS) {
    re.lastIndex = 0;
    const m = content.match(re);
    if (m) {
      violations++;
      console.error(
        `✗ NETWORK AUDIT VIOLATION: ${name} in ${relative(ROOT, file)} (${m.length} occurrence(s))`,
      );
    }
  }
}

if (violations > 0) {
  console.error(
    `\n✗ Zero-network audit FAILED: ${violations} network API usage(s) found outside ` +
      `src/bootstrap-model.ts. The extension must be fully offline after the one-time ` +
      `model bootstrap. Remove the offending calls (or move them into ` +
      `src/bootstrap-model.ts if they are genuinely part of model bootstrap).`,
  );
  process.exit(1);
}

console.log(`✓ Zero-network audit passed: ${scanned} file(s) scanned in src/, no network APIs outside src/bootstrap-model.ts.`);
process.exit(0);

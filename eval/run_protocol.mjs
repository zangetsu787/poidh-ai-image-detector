// eval/run_protocol.mjs
// End-to-end Playwright-CDP evaluation harness for the POIDH AI-image detector
// MV3 extension. Drives the BUILT extension (dist/, already by `npm run build`)
// in Chrome for Testing against a directory of labeled real/AI images:
//
//   1. builds an HTML gallery (grid of <img>) and serves it,
//   2. launches CfT with the extension, visits the page,
//   3. waits for per-image confidence badges to settle,
//   4. extracts each image's score from its [data-poidh-badge] wrapper,
//   5. PROVES OFFLINE INFERENCE: enables Network offline on the page session,
//      injects a NEW <img> (data-URI), and confirms a badge appears for it
//      within 30s (zero network dependency),
//   6. computes balanced accuracy @0.65 under BOTH scoring conventions and a
//      threshold sweep, writes eval/results.json.
//
// Scoring conventions at confidence threshold T:
//   (a) literal ROC operating point: predict AI if score>=T else real.
//       ALL labeled images counted in the denominator.
//   (b) selective classification: sub-threshold (score<T) images are excluded
//       from the denominator (the model "abstains"); coverage is reported too.
//
// CLI: node eval/run_protocol.mjs --dir <path> --manifest <path> \
//        --port <webPort> --debugging-port <cdpPort>
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchChrome } from './lib/launch.js';
import { createServer } from './lib/serve.js';
import { solidPng } from './make-samples.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');

// ---------- CLI ----------
function parseArgs(argv) {
  const out = { dir: null, manifest: null, port: 8123, debuggingPort: 9333 };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--dir') out.dir = argv[++i];
    else if (a === '--manifest') out.manifest = argv[++i];
    else if (a === '--port') out.port = Number(argv[++i]);
    else if (a === '--debugging-port') out.debuggingPort = Number(argv[++i]);
    else if (a === '--batch-size') out.batchSize = Number(argv[++i]);
    else if (a === '--help' || a === '-h') {
      console.log(
        'Usage: node eval/run_protocol.mjs --dir <dir> --manifest <path> ' +
          '[--port 8123] [--debugging-port 9333]'
      );
      process.exit(0);
    }
  }
  return out;
}

// ---------- helpers ----------
function escapeHtml(s) {
  return String(s).replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])
  );
}

function buildGallery(files) {
  const cards = files
    .map(
      (f) => `      <div class="card">
        <img src="/${encodeURIComponent(f)}" data-file="${escapeHtml(f)}" alt="${escapeHtml(f)}" />
        <p>${escapeHtml(f)}</p>
      </div>`
    )
    .join('\n');
  return `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>POIDH eval gallery</title>
    <style>
      body { font-family: system-ui, sans-serif; max-width: 900px; margin: 0 auto; padding: 24px; background: #f5f6f8; color: #222; }
      h1 { font-size: 22px; }
      .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 18px; margin-top: 18px; }
      .card { background: #fff; border: 1px solid #ddd; border-radius: 10px; padding: 12px; }
      .card img { width: 100%; height: 160px; object-fit: cover; border-radius: 6px; display: block; }
      .card p { font-size: 13px; margin: 8px 0 0; }
    </style>
  </head>
  <body>
    <h1>POIDH eval gallery</h1>
    <div class="grid">
${cards}
    </div>
  </body>
</html>`;
}

// Read every [data-poidh-badge] wrapper that contains an <img>, and parse the
// score from the wrapper's textContent (which equals the badge text "AI NN%").
async function extractScores(page) {
  return page.evaluate(() => {
    const out = [];
    for (const img of Array.from(document.images)) {
      const file = img.getAttribute('data-file') || img.getAttribute('alt') || img.src;
      const wrap = img.closest('[data-poidh-badge]');
      if (!wrap) {
        out.push({ file, status: 'pending' });
        continue;
      }
      const txt = (wrap.textContent || '').trim();
      const m = txt.match(/AI\s+(\d+)%/);
      if (!m) {
        out.push({ file, status: 'error', text: txt });
        continue;
      }
      out.push({ file, status: 'ok', score: Number(m[1]), text: txt });
    }
    return out;
  });
}

async function waitForSettle(page, fileCount, { timeoutMs = 30000, intervalMs = 750 } = {}) {
  const end = Date.now() + timeoutMs;
  let last = [];
  while (Date.now() < end) {
    await page.waitForTimeout(intervalMs);
    last = await extractScores(page);
    const terminal = last.filter((r) => r.status === 'ok' || r.status === 'error').length;
    if (terminal >= fileCount) break;
  }
  return last;
}

async function waitForOfflineBadge(page, { timeoutMs = 30000, intervalMs = 750 } = {}) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    await page.waitForTimeout(intervalMs);
    const r = await page.evaluate(() => {
      const img = document.getElementById('offline-proof');
      if (!img) return { found: false };
      const w = img.closest('[data-poidh-badge]');
      const txt = w ? (w.textContent || '').trim() : '';
      const m = txt.match(/AI\s+(\d+)%/);
      return { found: true, wrapped: !!w, text: txt, score: m ? Number(m[1]) : null };
    });
    if (r.wrapped && (r.score !== null || /ERR/.test(r.text || ''))) {
      return { passed: r.score !== null, ...r, waitedMs: Date.now() - start };
    }
  }
  return { passed: false, found: false, wrapped: false, text: '', score: null, waitedMs: Date.now() - start };
}

// ---------- scoring ----------
function meanNonNull(arr) {
  const v = arr.filter((x) => Number.isFinite(x));
  if (!v.length) return NaN;
  return v.reduce((a, b) => a + b, 0) / v.length;
}

// Convention (a): literal ROC operating point. All labeled images counted.
function balancedAccuracyFull(rows, T) {
  let tp = 0, fn = 0, tn = 0, fp = 0;
  for (const r of rows) {
    const pred = r.score / 100 >= T ? 'ai' : 'real';
    if (r.label === 'ai' && pred === 'ai') tp++;
    else if (r.label === 'ai' && pred === 'real') fn++;
    else if (r.label === 'real' && pred === 'real') tn++;
    else if (r.label === 'real' && pred === 'ai') fp++;
  }
  const sens = tp + fn === 0 ? NaN : tp / (tp + fn);
  const spec = tn + fp === 0 ? NaN : tn / (tn + fp);
  return { tp, fn, tn, fp, sensitivity: sens, specificity: spec, balanced_accuracy: meanNonNull([sens, spec]) };
}

// Convention (b): selective classification. Sub-threshold images excluded.
function balancedAccuracySelective(rows, T) {
  // score is a percentage (0-100); T is a fraction (0-1). Normalize.
  const covered = rows.filter((r) => r.score / 100 >= T);
  const coverage = rows.length ? covered.length / rows.length : 0;
  // Among covered, prediction is always "ai" (threshold rule), so:
  //   ai & covered => correct (tp); real & covered => misclassified (fp).
  let tp = 0, fp = 0;
  for (const r of covered) if (r.label === 'ai') tp++; else fp++;
  const selectiveAccuracy = covered.length ? tp / covered.length : NaN;

  const aiCovered = covered.filter((r) => r.label === 'ai');
  const realCovered = covered.filter((r) => r.label === 'real');
  const sens = aiCovered.length ? tp / aiCovered.length : NaN; // all ai in covered => pred ai
  const spec = realCovered.length ? 0 / realCovered.length : NaN; // no real in covered => pred real
  return {
    coverage,
    covered: covered.length,
    total: rows.length,
    tp,
    fp,
    selective_accuracy: selectiveAccuracy,
    sensitivity: sens,
    specificity: spec,
    balanced_accuracy: meanNonNull([sens, spec]),
  };
}

// ---------- main ----------
async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (!args.dir) {
    console.error('ERROR: --dir <path> is required');
    process.exit(2);
  }
  const dir = path.resolve(args.dir);
  if (!fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) {
    console.error(`ERROR: --dir not a directory: ${dir}`);
    process.exit(2);
  }

  // Resolve the file list + optional label map.
  let files;
  const labelMap = new Map();
  if (args.manifest) {
    const mpath = path.resolve(args.manifest);
    const manifest = JSON.parse(fs.readFileSync(mpath, 'utf8'));
    files = manifest.map((x) => x.file);
    for (const x of manifest) labelMap.set(x.file, x.label);
  } else {
    files = fs.readdirSync(dir).filter((f) => /\.(png|jpe?g|gif|webp|bmp)$/i.test(f));
  }
  // Only keep files that actually exist in the served dir.
  files = files.filter((f) => fs.existsSync(path.join(dir, f)));
  if (!files.length) {
    console.error(`ERROR: no image files found in ${dir}`);
    process.exit(2);
  }

  const { proc, browser, port } = await launchChrome({ debuggingPort: args.debuggingPort });
  const ctx = browser.contexts()[0];

  const consoleErrors = [];

  // Batched evaluation: serve chunks of images on separate gallery pages
  // (a single huge page never finishes 'load' and starves the SW queue).
  const batchSize = args.batchSize || 100;
  const allScored = [];
  let page = null;
  for (let i = 0; i < files.length; i += batchSize) {
    const chunk = files.slice(i, i + batchSize);
    const server = createServer({ rootDir: dir, port: args.port, indexHtml: buildGallery(chunk) });
    const pageUrl = `http://127.0.0.1:${args.port}/?batch=${Math.floor(i / batchSize)}`;
    console.log(`[harness] batch ${Math.floor(i / batchSize) + 1}/${Math.ceil(files.length / batchSize)} (${chunk.length} images)`);
    if (!page) {
      page = await ctx.newPage();
      await page.setViewportSize({ width: 1000, height: 800 });
      page.on('console', (m) => {
        if (m.type() === 'error') consoleErrors.push(m.text().slice(0, 200));
      });
      page.on('pageerror', (e) => consoleErrors.push('pageerror: ' + e.message.slice(0, 200)));
    }
    await page.goto(pageUrl, { waitUntil: 'domcontentloaded', timeout: 90000 });
    const settled = await waitForSettle(page, chunk.length, { timeoutMs: 120000 });
    for (const r of settled) {
      if (r.status === 'ok') allScored.push(r);
    }
    server.close();
  }

  const T = 0.65; // confidence threshold (fraction)
  const scored = allScored.map((r) => ({
    file: r.file,
    label: labelMap.get(r.file) || null,
    score: r.score,
    text: r.text,
    predicted: r.score / 100 >= T ? 'ai' : 'real',
  }));
  const skipped = files
    .filter((f) => !allScored.some((r) => r.file === f))
    .map((f) => ({ file: f, status: 'missing' }));

  // 2) OFFLINE PROOF
  console.log('[harness] enabling offline network conditions on page session...');
  const session = await page.context().newCDPSession(page);
  await session.send('Network.enable');
  await session.send('Network.emulateNetworkConditions', {
    offline: true,
    latency: 0,
    downloadThroughput: -1,
    uploadThroughput: -1,
  });
  // Inject a NEW image as a data-URI (no network needed to load it either).
  // NOTE: the content-script MutationObserver calls h(addedNode), and h() only
  // finds DESCENDANT <img> via querySelectorAll('img'). Appending a bare <img>
  // leaf to <body> is therefore never discovered. We must inject it INSIDE a
  // wrapper element so h(wrapper) finds the <img> and queues it for analysis.
  const proofColor = [123, 200, 80];
  const dataUri = 'data:image/png;base64,' + solidPng(200, 200, proofColor).toString('base64');
  await page.evaluate((uri) => {
    const wrap = document.createElement('div');
    wrap.id = 'offline-proof-wrap';
    const img = document.createElement('img');
    img.src = uri;
    img.width = 200;
    img.height = 200;
    img.style.width = '200px';
    img.style.height = '200px';
    img.style.display = 'block';
    img.id = 'offline-proof';
    img.setAttribute('data-file', 'offline-proof');
    wrap.appendChild(img);
    document.body.appendChild(wrap);
  }, dataUri);
  console.log('[harness] injected new <img> offline; waiting <=30s for its badge...');
  const proof = await waitForOfflineBadge(page, { timeoutMs: 30000 });
  // restore network (housekeeping)
  try {
    await session.send('Network.emulateNetworkConditions', {
      offline: false,
      latency: 0,
      downloadThroughput: -1,
      uploadThroughput: -1,
    });
  } catch {
    /* ignore */
  }

  // 3) scoring (only over labeled, scored images)
  const labeled = scored.filter((r) => r.label === 'real' || r.label === 'ai');
  const literal = balancedAccuracyFull(labeled, T);
  const selective = balancedAccuracySelective(labeled, T);

  const sweepThresholds = [0.5, 0.6, 0.65, 0.7, 0.75, 0.8];
  const sweep = sweepThresholds.map((t) => ({
    threshold: t,
    literal_balanced_accuracy: balancedAccuracyFull(labeled, t).balanced_accuracy,
    selective_balanced_accuracy: balancedAccuracySelective(labeled, t).balanced_accuracy,
    selective_coverage: balancedAccuracySelective(labeled, t).coverage,
  }));

  // ---------- print report ----------
  console.log('\n================ PER-IMAGE RESULTS ================');
  for (const r of scored) {
    console.log(
      `  ${r.file.padEnd(14)} label=${String(r.label).padEnd(5)} score=${String(r.score).padStart(3)}%  -> ${r.predicted.toUpperCase()}`
    );
  }
  if (skipped.length) {
    console.log('  -- skipped / not analyzed --');
    for (const s of skipped)
      console.log(`  ${String(s.file).padEnd(14)} status=${s.status}${s.text ? ' text=' + s.text : ''}`);
  }

  console.log('\n================ BALANCED ACCURACY @ 0.65 ================');
  console.log('  (a) literal ROC operating point (ALL images counted):');
  console.log(
    `      balanced_accuracy=${fmt(literal.balanced_accuracy)}  sensitivity=${fmt(literal.sensitivity)}  specificity=${fmt(literal.specificity)}  (tp=${literal.tp} fn=${literal.fn} tn=${literal.tn} fp=${literal.fp})`
  );
  console.log('  (b) selective classification (sub-threshold excluded, coverage reported):');
  console.log(
    `      balanced_accuracy=${fmt(selective.balanced_accuracy)}  coverage=${fmt(selective.coverage)}  selective_accuracy=${fmt(selective.selective_accuracy)}  (covered=${selective.covered}/${selective.total})`
  );

  console.log('\n================ THRESHOLD SWEEP ================');
  console.log('  thr    literal_BA   selective_BA   coverage');
  for (const s of sweep) {
    console.log(
      `  ${String(s.threshold).padEnd(6)} ${fmt(s.literal_balanced_accuracy).padEnd(12)} ${fmt(s.selective_balanced_accuracy).padEnd(14)} ${fmt(s.selective_coverage)}`
    );
  }

  console.log('\n================ OFFLINE INFERENCE PROOF ================');
  console.log(`  passed=${proof.passed}  waitedMs=${proof.waitedMs}  badgeText=${JSON.stringify(proof.text)}`);

  if (consoleErrors.length) {
    console.log('\n[diagnostics] page console errors:');
    for (const e of consoleErrors.slice(0, 10)) console.log('  ' + e);
  }

  // ---------- write results.json ----------
  const results = {
    generated_at: new Date().toISOString(),
    dir,
    manifest: args.manifest || null,
    threshold: T,
    per_image: scored,
    skipped: skipped.map((s) => ({ file: s.file, status: s.status, text: s.text || null })),
    balanced_accuracy: {
      threshold: T,
      literal: literal,
      selective: selective,
    },
    threshold_sweep: sweep,
    offline_proof: {
      passed: proof.passed,
      waitedMs: proof.waitedMs,
      badge_text: proof.text || null,
      score: proof.score,
    },
    page_console_errors: consoleErrors,
  };
  const outPath = path.resolve(__dirname, 'results.json');
  fs.writeFileSync(outPath, JSON.stringify(results, null, 2));
  console.log(`\n[harness] wrote ${outPath}`);

  // ---------- teardown ----------
  await browser.close();
  proc.kill();
  server.close();

  const ok = proof.passed;
  console.log(`\n[harness] DONE. offline_proof_passed=${ok}`);
  process.exit(ok ? 0 : 1);
}

function fmt(n) {
  return Number.isFinite(n) ? n.toFixed(4) : 'n/a';
}

main().catch((e) => {
  console.error('HARNESS ERROR:', e);
  process.exit(1);
});

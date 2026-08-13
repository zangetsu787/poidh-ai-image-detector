/**
 * sw.ts — MV3 background service worker (module type).
 *
 * Responsibilities:
 *   - Receive ANALYZE requests from content scripts (data URLs, never raw
 *     network URLs), run inference through the WASM session, reply with a
 *     confidence score.
 *   - Serialize inference through a FIFO queue so the single ORT session is
 *     never contended and memory stays bounded.
 *   - Persist per-tab results to chrome.storage.local for the popup.
 *   - Answer MODEL_STATUS queries.
 *
 * Zero network I/O here: model bytes come from IndexedDB only (bootstraped by
 * bootstrap-model.ts). This file is covered by the network audit gate.
 */

import type { ContentRequest, ContentResponse, DetectionResult, ModelStatus, TabResult } from './types';
import { RESULTS_STORE_KEY } from './types';
import { runInference, getSession, resetSession } from './inference';
import { MODEL_CONFIG } from './model-config';
import { readModelFromCache } from './bootstrap-model';

// ---------------------------------------------------------------------------
// Inference queue (FIFO, concurrency 1)
// ---------------------------------------------------------------------------

interface QueueItem {
  request: Extract<ContentRequest, { type: 'ANALYZE' }>;
  resolve: (r: import('./inference').InferenceResult) => void;
  reject: (e: Error) => void;
}

const queue: QueueItem[] = [];
let draining = false;

function enqueue(item: QueueItem): void {
  if (queue.length >= MODEL_CONFIG.MAX_QUEUE) {
    item.reject(new Error('queue full; image skipped'));
    return;
  }
  queue.push(item);
  void drain();
}

async function drain(): Promise<void> {
  if (draining) return;
  draining = true;
  try {
    while (queue.length > 0) {
      const item = queue.shift()!;
      try {
        const bitmap = await decodeDataUrl(item.request.imageDataUrl);
        const result = await runInference(bitmap);
        bitmap.close?.();
        item.resolve(result);
      } catch (err) {
        item.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  } finally {
    draining = false;
  }
}

async function decodeDataUrl(dataUrl: string): Promise<ImageBitmap> {
  if (typeof createImageBitmap !== 'function') {
    throw new Error('createImageBitmap unavailable in this context');
  }
  // Decode without the network stack: data URLs are decoded locally with atob.
  // The audit gate whitelists network APIs only in src/bootstrap-model.ts.
  const comma = dataUrl.indexOf(',');
  if (comma < 0) throw new Error('malformed data URL');
  const meta = dataUrl.slice(0, comma);
  const payload = dataUrl.slice(comma + 1);
  const bytes = meta.includes(';base64') ? base64ToBytes(payload) : new TextEncoder().encode(decodeURIComponent(payload));
  const ab = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const blob = new Blob([ab], { type: meta.match(/^data:([^;]+)/)?.[1] ?? 'image/png' });
  return await createImageBitmap(blob);
}

function base64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

// ---------------------------------------------------------------------------
// Per-tab result store (mirrored to chrome.storage.local for the popup)
// ---------------------------------------------------------------------------

type ResultsByTab = Record<string, TabResult[]>;

function readResults(): Promise<ResultsByTab> {
  return chrome.storage.local.get(RESULTS_STORE_KEY).then((v) => (v[RESULTS_STORE_KEY] as ResultsByTab) ?? {});
}

function writeResults(results: ResultsByTab): Promise<void> {
  return chrome.storage.local.set({ [RESULTS_STORE_KEY]: results });
}

let persistTimer: ReturnType<typeof setTimeout> | null = null;
function schedulePersist(): void {
  if (persistTimer) clearTimeout(persistTimer);
  persistTimer = setTimeout(() => {
    void persistNow();
  }, 500);
}

let dirtyResults: ResultsByTab | null = null;
async function persistNow(): Promise<void> {
  if (!dirtyResults) return;
  const results = dirtyResults;
  dirtyResults = null;
  await writeResults(results);
}

async function storeResult(tabId: number, result: TabResult): Promise<void> {
  const results = await readResults();
  const key = String(tabId);
  const list = (results[key] ?? []).filter((r) => r.id !== result.id);
  list.push(result);
  list.sort((a, b) => b.score - a.score);
  list.splice(200); // keep the popup list bounded
  results[key] = list;
  dirtyResults = results;
  schedulePersist();
}

// ---------------------------------------------------------------------------
// Messaging
// ---------------------------------------------------------------------------

chrome.runtime.onMessage.addListener(
  (msg: ContentRequest, sender, sendResponse: (r: ContentResponse | ModelStatus) => void) => {
    if (!msg || typeof msg.type !== 'string') return false;

    if (msg.type === 'MODEL_STATUS') {
      void (async (): Promise<void> => {
        try {
          const cached = await readModelFromCache();
          if (cached && cached.byteLength > 0) {
            sendResponse({ state: 'ready', modelUrl: undefined, message: 'model cached in IndexedDB' } satisfies ModelStatus);
          } else {
            sendResponse({ state: 'missing', message: 'no model in cache; place src/assets/model.onnx and reload' } satisfies ModelStatus);
          }
        } catch (e) {
          sendResponse({ state: 'unavailable', message: String(e) } satisfies ModelStatus);
        }
      })();
      return true; // async response
    }

    if (msg.type === 'ANALYZE') {
      const tabId = sender.tab?.id ?? 0;
      const id = msg.id;
      const started = Date.now();

      new Promise<import('./inference').InferenceResult>((resolve, reject) => {
        enqueue({
          request: msg,
          resolve,
          reject,
        });
      })
        .then((det) => {
          const tabResult: TabResult = {
            id,
            score: det.score,
            calibrated: det.calibrated,
            analyzedAt: started,
            label: msg.label || '(untitled image)',
            src: msg.src,
            width: msg.width,
            height: msg.height,
          };
          void storeResult(tabId, tabResult);
          sendResponse({ ok: true, result: tabResult } satisfies ContentResponse);
        })
        .catch((err: Error) => {
          sendResponse({ ok: false, error: err.message } satisfies ContentResponse);
        });
      return true; // async response
    }

    return false;
  },
);

// ---------------------------------------------------------------------------
// Startup: warm the session and validate the model once (no network).
// ---------------------------------------------------------------------------

chrome.runtime.onInstalled.addListener(() => {
  void warmup();
});

chrome.runtime.onStartup.addListener(() => {
  void warmup();
});

async function warmup(): Promise<void> {
  try {
    await getSession();
    console.info('[poidh] inference session ready (WASM)');
  } catch (e) {
    console.warn('[poidh] warmup failed — model may be missing; pages will show an error badge.', e);
  }
}

// Dev-only: allow the popup to force a session reset (e.g. after dropping a
// new model.onnx into the cache). Not wired to any UI by default.
chrome.runtime.onMessage.addListener((msg: { type?: string }, _sender, sendResponse) => {
  if (msg?.type === 'RESET_SESSION') {
    resetSession();
    sendResponse({ ok: true });
    return false;
  }
  return false;
});

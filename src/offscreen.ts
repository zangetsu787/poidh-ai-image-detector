/**
 * offscreen.ts — the inference engine, hosted in an MV3 Offscreen Document.
 *
 * WHY OFFSCREEN AND NOT THE SERVICE WORKER:
 *   onnxruntime-web's WASM glue uses a dynamic import() for its Emscripten
 *   module. Chrome throws `TypeError: import() is disallowed on
 *   ServiceWorkerGlobalScope by the HTML spec` in the SW, so ORT cannot
 *   initialize there. An offscreen document is a real DOM context (window,
 *   createImageBitmap, import(), WebGPU-capable) while remaining invisible
 *   to the user and entirely local. The service worker is a thin router
 *   (see sw.ts); this document owns the ORT session and the FIFO queue.
 *
 * Zero network I/O: model bytes come from IndexedDB via bootstrap-model.ts
 * (the only network-whitelisted module). Covered by the audit gate.
 */

import type { OffscreenRequest, OffscreenResponse } from './types';
import { runInference, getSession, resetSession } from './inference';
import { MODEL_CONFIG } from './model-config';
import { readModelFromCache } from './bootstrap-model';

// ---------------------------------------------------------------------------
// FIFO inference queue (concurrency 1, same discipline as the old SW code)
// ---------------------------------------------------------------------------

interface QueueItem {
  id: string;
  imageDataUrl: string;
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
        const bitmap = await decodeDataUrl(item.imageDataUrl);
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
  // Decode without the network stack: data URLs are decoded locally with atob.
  const comma = dataUrl.indexOf(',');
  if (comma < 0) throw new Error('malformed data URL');
  const meta = dataUrl.slice(0, comma);
  const payload = dataUrl.slice(comma + 1);
  const bytes = meta.includes(';base64')
    ? base64ToBytes(payload)
    : new TextEncoder().encode(decodeURIComponent(payload));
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
// Messaging: served to the SW router
// ---------------------------------------------------------------------------

chrome.runtime.onMessage.addListener(
  (msg: OffscreenRequest, _sender, sendResponse: (r: OffscreenResponse) => void) => {
    if (!msg || typeof msg.type !== 'string') return false;

    if (msg.type === 'MODEL_STATUS') {
      void (async (): Promise<void> => {
        try {
          const cached = await readModelFromCache();
          if (cached && cached.byteLength > 0) {
            sendResponse({ state: 'ready', modelUrl: undefined, message: 'model cached in IndexedDB' });
          } else {
            sendResponse({ state: 'missing', message: 'no model in cache; place src/assets/model.onnx and reload' });
          }
        } catch (e) {
          sendResponse({ state: 'unavailable', message: String(e) });
        }
      })();
      return true;
    }

    if (msg.type === 'RESET_SESSION') {
      resetSession();
      sendResponse({ ok: true });
      return false;
    }

    if (msg.type === 'PIX_INFER') {
      enqueue({
        id: msg.id,
        imageDataUrl: msg.imageDataUrl,
        resolve: (r) => sendResponse({ ok: true, result: { id: msg.id, score: r.score, calibrated: r.calibrated, analyzedAt: Date.now() } }),
        reject: (e) => sendResponse({ ok: false, error: e.message }),
      });
      return true;
    }

    return false;
  },
);

// Warm the ORT session as soon as the offscreen document loads.
void (async (): Promise<void> => {
  try {
    await getSession();
    console.info('[poidh] offscreen inference session ready (WASM)');
  } catch (e) {
    console.warn('[poidh] offscreen warmup failed — model may be missing; pages will show an error badge.', e);
  }
})();

/**
 * sw.ts — MV3 background service worker (module type): thin router only.
 *
 * onnxruntime-web CANNOT initialize inside a service worker (its WASM glue
 * uses dynamic import(), which Chrome disallows on ServiceWorkerGlobalScope),
 * so all inference runs in an offscreen document (src/offscreen.ts). This
 * worker's job:
 *   - ensure the offscreen document exists (create once, reuse)
 *   - route ANALYZE / MODEL_STATUS / RESET_SESSION to it
 *   - persist per-tab results to chrome.storage.local for the popup
 *
 * Zero network I/O here. Covered by the audit gate.
 */

import type { ContentRequest, ContentResponse, ModelStatus, OffscreenRequest, OffscreenResponse, TabResult } from './types';
import { RESULTS_STORE_KEY } from './types';

// ---------------------------------------------------------------------------
// Offscreen document lifecycle
// ---------------------------------------------------------------------------

async function ensureOffscreen(): Promise<void> {
  const has = await chrome.offscreen.hasDocument();
  if (!has) {
    await chrome.offscreen.createDocument({
      url: 'offscreen.html',
      reasons: ['BLOBS'],
      justification:
        'Runs ONNX Runtime WASM inference for fully-local AI-image detection; MV3 service workers reject ORT dynamic import(), so inference lives in an offscreen document.',
    });
  }
}

async function forwardToOffscreen(msg: OffscreenRequest): Promise<OffscreenResponse> {
  await ensureOffscreen();
  return (await chrome.runtime.sendMessage(msg)) as OffscreenResponse;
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
// Messaging: route content-script requests to the offscreen engine
// ---------------------------------------------------------------------------

chrome.runtime.onMessage.addListener(
  (msg: ContentRequest, sender, sendResponse: (r: ContentResponse | ModelStatus) => void) => {
    if (!msg || typeof msg.type !== 'string') return false;

    if (msg.type === 'MODEL_STATUS') {
      void (async (): Promise<void> => {
        try {
          const reply = (await forwardToOffscreen({ type: 'MODEL_STATUS' })) as ModelStatus;
          sendResponse(reply);
        } catch (e) {
          sendResponse({ state: 'unavailable', message: String(e) } satisfies ModelStatus);
        }
      })();
      return true;
    }

    if (msg.type === 'ANALYZE') {
      const tabId = sender.tab?.id ?? 0;
      const id = msg.id;
      const started = Date.now();

      void (async (): Promise<void> => {
        try {
          const reply = (await forwardToOffscreen({ type: 'PIX_INFER', id, imageDataUrl: msg.imageDataUrl })) as ContentResponse;
          if (reply.ok) {
            const tabResult: TabResult = {
              ...reply.result,
              label: msg.label || '(untitled image)',
              src: msg.src,
              width: msg.width,
              height: msg.height,
            };
            void storeResult(tabId, tabResult);
            sendResponse({ ok: true, result: tabResult } satisfies ContentResponse);
          } else {
            sendResponse({ ok: false, error: reply.error } satisfies ContentResponse);
          }
        } catch (e) {
          sendResponse({ ok: false, error: e instanceof Error ? e.message : String(e) } satisfies ContentResponse);
        }
      })();
      return true;
    }

    return false;
  },
);

// Dev-only: allow the popup to force a session reset (e.g. after dropping a
// new model.onnx into the cache). Routed to the offscreen engine.
chrome.runtime.onMessage.addListener((msg: { type?: string }, _sender, sendResponse) => {
  if (msg?.type === 'RESET_SESSION') {
    void (async (): Promise<void> => {
      try {
        const reply = await forwardToOffscreen({ type: 'RESET_SESSION' });
        sendResponse(reply);
      } catch (e) {
        sendResponse({ ok: false, error: e instanceof Error ? e.message : String(e) });
      }
    })();
    return true;
  }
  return false;
});

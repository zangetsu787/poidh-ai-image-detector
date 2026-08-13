/**
 * bootstrap-model.ts — THE ONLY module allowed to perform network I/O.
 *
 * The static audit gate (tools/audit-network.mjs, wired into `npm run build`)
 * scans all of src/ for fetch / XMLHttpRequest / WebSocket /
 * navigator.sendBeacon / importScripts and FAILS the build if any occur
 * outside this file. Keep it that way: all other modules must read the model
 * from IndexedDB, never from the network.
 *
 * Flow:
 *   1. If a valid copy is already in IndexedDB -> return it (no network).
 *   2. Otherwise load the bundled asset via chrome.runtime.getURL() (a
 *      chrome-extension:// URL — still local, but routed through fetch so the
 *      audit whitelist applies) and store it in IndexedDB.
 *   3. If a MODEL_URL is configured AND the bundled asset is missing, fetch it
 *      exactly once, store it, and never again.
 */

import { MODEL_CONFIG } from './model-config';
import { MODEL_CACHE_DB, MODEL_CACHE_STORE, MODEL_CACHE_KEY } from './types';

/** Hard kill-switch: when false, NO network activity of any kind is possible
 *  from this module. Flip to true only while actively bootstrapping a remote
 *  model during development, then flip back. */
const NETWORK_ENABLED = false;

export interface BootstrapOutcome {
  ok: boolean;
  source: 'idb' | 'bundled' | 'remote' | 'error';
  bytes: number;
  error?: string;
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(MODEL_CACHE_DB, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(MODEL_CACHE_STORE)) {
        db.createObjectStore(MODEL_CACHE_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('indexedDB open failed'));
  });
}

export async function readModelFromCache(): Promise<ArrayBuffer | null> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(MODEL_CACHE_STORE, 'readonly');
    const get = tx.objectStore(MODEL_CACHE_STORE).get(MODEL_CACHE_KEY);
    get.onsuccess = () => {
      const v = get.result;
      resolve(v instanceof ArrayBuffer ? v : v?.buffer instanceof ArrayBuffer ? (v.buffer as ArrayBuffer) : null);
    };
    get.onerror = () => reject(get.error ?? new Error('cache read failed'));
  });
}

function writeModelToCache(buffer: ArrayBuffer): Promise<void> {
  return new Promise((resolve, reject) => {
    openDb().then((db) => {
      const tx = db.transaction(MODEL_CACHE_STORE, 'readwrite');
      tx.objectStore(MODEL_CACHE_STORE).put(buffer, MODEL_CACHE_KEY);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('cache write failed'));
    }, reject);
  });
}

function bundledModelUrl(): string {
  // The asset is emitted by the vite `emit-model-asset` plugin as
  // dist/assets/model.onnx (fixed name), so the URL is stable across builds.
  return chrome.runtime.getURL(`assets/${MODEL_CONFIG.BUNDLED_MODEL}`);
}

async function fetchBytes(url: string): Promise<ArrayBuffer> {
  const res = await fetch(url); // eslint-disable-line no-undef
  if (!res.ok) throw new Error(`fetch failed: ${res.status} ${res.statusText}`);
  return await res.arrayBuffer();
}

/**
 * Returns the model bytes, preferring (in order): IndexedDB cache ->
 * bundled asset -> one-time remote MODEL_URL (only when NETWORK_ENABLED).
 */
export async function bootstrapModel(): Promise<BootstrapOutcome> {
  try {
    const cached = await readModelFromCache();
    if (cached && cached.byteLength > 0) {
      return { ok: true, source: 'idb', bytes: cached.byteLength };
    }
  } catch (e) {
    console.warn('[poidh] cache read failed, falling back to bundled asset', e);
  }

  // Bundled asset (local chrome-extension:// fetch — same-origin, offline).
  try {
    const buf = await fetchBytes(bundledModelUrl());
    await writeModelToCache(buf);
    return { ok: true, source: 'bundled', bytes: buf.byteLength };
  } catch {
    /* bundled asset may not exist yet (dev without model) */
  }

  // One-time remote bootstrap (dev only; kill-switched off by default).
  if (NETWORK_ENABLED && MODEL_CONFIG.MODEL_URL) {
    try {
      const buf = await fetchBytes(MODEL_CONFIG.MODEL_URL);
      await writeModelToCache(buf);
      return { ok: true, source: 'remote', bytes: buf.byteLength };
    } catch (e) {
      return { ok: false, source: 'error', bytes: 0, error: String(e) };
    }
  }

  return {
    ok: false,
    source: 'error',
    bytes: 0,
    error:
      'Model unavailable: no cached copy, no bundled asset, and remote bootstrap is disabled. ' +
      'Place the ONNX artifact at src/assets/model.onnx and rebuild.',
  };
}

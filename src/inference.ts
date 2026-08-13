/**
 * inference.ts — ONNX Runtime Web (WASM) session wrapper.
 *
 * Runs in the extension service worker (no DOM available): image data arrives
 * as data URLs from the content script, is decoded with createImageBitmap,
 * resized to 224x224 on an OffscreenCanvas, normalized to CHW float32, and fed
 * to the ONNX model. The model bytes always come from IndexedDB (populated
 * once by bootstrap-model.ts) — this module performs zero network I/O.
 */

import * as ort from 'onnxruntime-web';
import { MODEL_CONFIG, type ExecutionProvider } from './model-config';
import { bootstrapModel, readModelFromCache } from './bootstrap-model';

export interface InferenceResult {
  /** 0..1 probability the image is AI-generated. */
  score: number;
  /** True when the score is far enough from 0.5 to be trustworthy. */
  calibrated: boolean;
  /** Latency of the session run in ms. */
  latencyMs: number;
}

let sessionPromise: Promise<ort.InferenceSession> | null = null;

function wasmPaths(): string {
  // ORT glue + wasm were copied to dist/ort by the vite plugin. chrome.runtime
  // is available in the service worker.
  return chrome.runtime.getURL('ort/');
}

async function createSession(): Promise<ort.InferenceSession> {
  const outcome = await bootstrapModel();
  if (!outcome.ok) {
    throw new Error(outcome.error ?? 'model bootstrap failed');
  }
  const bytes = await readModelFromCache();
  if (!bytes) {
    throw new Error('model bytes missing from IndexedDB after bootstrap');
  }

  // WASM is the default EP (small CNN inference ~80ms, no GPU dependency).
  // WebGPU is available in MV3 service workers since Chrome 124 but requires
  // extra shader compile time on first run; make it opt-in via MODEL_CONFIG.
  const ep = MODEL_CONFIG.EP as ExecutionProvider;
  const eps: ExecutionProvider[] = ep === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'];

  ort.env.wasm.wasmPaths = wasmPaths();
  ort.env.wasm.numThreads = MODEL_CONFIG.NUM_THREADS; // MUST stay 1 (no SharedArrayBuffer on chrome-extension://)

  return await ort.InferenceSession.create(bytes, {
    executionProviders: eps,
    graphOptimizationLevel: 'all',
  });
}

/** Lazily created singleton session; never touches the network after the
 *  first bootstrap (which itself is cached in IndexedDB). */
export function getSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    sessionPromise = createSession().catch((err) => {
      sessionPromise = null; // allow retry on next call
      throw err;
    });
  }
  return sessionPromise;
}

/** Reset the cached session (used after model re-bootstrap in dev). */
export function resetSession(): void {
  sessionPromise = null;
}

/**
 * Preprocesses a decoded ImageBitmap into a Float32Array of shape
 * [1, C, H, W] with per-channel mean/std normalization, ready for ONNX.
 */
export async function preprocess(bitmap: ImageBitmap): Promise<Float32Array> {
  const size = MODEL_CONFIG.INPUT_SIZE;
  const canvas = new OffscreenCanvas(size, size);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('OffscreenCanvas 2d context unavailable');

  // Cover-crop to square, then resize — matches training-time augmentation.
  const sw = bitmap.width;
  const sh = bitmap.height;
  const side = Math.min(sw, sh);
  ctx.drawImage(bitmap, (sw - side) / 2, (sh - side) / 2, side, side, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);

  const out = new Float32Array(3 * size * size);
  const mean = MODEL_CONFIG.MEAN;
  const std = MODEL_CONFIG.STD;
  const n = size * size;
  for (let i = 0; i < n; i++) {
    const r = data[i * 4] / 255;
    const g = data[i * 4 + 1] / 255;
    const b = data[i * 4 + 2] / 255;
    out[i] = (r - mean[0]) / std[0]; // channel 0 (R)
    out[n + i] = (g - mean[1]) / std[1]; // channel 1 (G)
    out[2 * n + i] = (b - mean[2]) / std[2]; // channel 2 (B)
  }
  return out;
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

function softmax2(logits: Float32Array | number[]): [number, number] {
  const a = logits[0];
  const b = logits[1] ?? 0;
  const m = Math.max(a, b);
  const ea = Math.exp(a - m);
  const eb = Math.exp(b - m);
  return [ea / (ea + eb), eb / (ea + eb)];
}

/**
 * Runs inference on a decoded ImageBitmap and returns an AI-probability.
 * Handles both 2-class softmax heads and single-logit sigmoid heads.
 */
export async function runInference(bitmap: ImageBitmap): Promise<InferenceResult> {
  const session = await getSession();
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const size = MODEL_CONFIG.INPUT_SIZE;

  const inputTensor = new ort.Tensor('float32', await preprocess(bitmap), [1, 3, size, size]);
  const t0 = performance.now();
  const feeds: Record<string, ort.Tensor> = { [inputName]: inputTensor };
  const results = await session.run(feeds);
  const t1 = performance.now();
  const output = results[outputName];

  let score: number;
  const flat = Array.from(output.data as ArrayLike<number>);
  if (flat.length >= 2) {
    // 2-class head: [natural, ai] (or [ai, natural] — see below).
    const [p0, p1] = softmax2(flat);
    score = p1;
  } else {
    score = sigmoid(flat[0] ?? 0);
  }
  // Guard against reversed label order: if the model was trained with
  // [ai, natural], scores would be inverted. We assume [natural, ai] (class 1
  // = AI) — flip with MODEL_CONFIG if your checkpoint differs.
  const clamped = Math.min(1, Math.max(0, score));
  const calibrated = clamped >= MODEL_CONFIG.CALIBRATION_THRESHOLD || clamped <= 1 - MODEL_CONFIG.CALIBRATION_THRESHOLD;

  return { score: clamped, calibrated, latencyMs: Math.round(t1 - t0) };
}

/**
 * Shared types for the content script <-> service worker message protocol.
 * Everything crossing the boundary is typed through these.
 */

/** A single analyzed image result as stored for popup display. */
export interface DetectionResult {
  /** Stable id (matches the id the content script sent). */
  id: string;
  /** 0..1 probability that the image is AI-generated. */
  score: number;
  /** True when the model output was extreme enough to trust. */
  calibrated: boolean;
  /** Epoch ms of when inference finished. */
  analyzedAt: number;
  /** Optional error string when analysis failed (score then undefined-ish). */
  error?: string;
}

/** Result cached in the popup list store, keyed by tab id. */
export interface TabResult extends DetectionResult {
  /** Short human label, e.g. the alt text or a truncated src. */
  label: string;
  /** URL or data-URI of the analyzed image. */
  src: string;
  /** Natural pixel dimensions when known. */
  width?: number;
  height?: number;
}

/** Inbound request from content script. */
export type ContentRequest =
  | { type: 'ANALYZE'; id: string; imageDataUrl: string; label: string; src: string; width?: number; height?: number }
  | { type: 'MODEL_STATUS' };

/** SW -> offscreen document request (routed through chrome.runtime). */
export type OffscreenRequest =
  | { type: 'PIX_INFER'; id: string; imageDataUrl: string }
  | { type: 'MODEL_STATUS' }
  | { type: 'RESET_SESSION' };

/** Offscreen document -> SW response. */
export type OffscreenResponse = ContentResponse | ModelStatus | { ok: true };

/** Outbound response to content script. */
export type ContentResponse =
  | { ok: true; result: DetectionResult }
  | { ok: false; error: string };

/** Model readiness answer. */
export interface ModelStatus {
  state: 'ready' | 'loading' | 'missing' | 'unavailable';
  modelUrl?: string;
  message?: string;
}

export const MODEL_CACHE_DB = 'poidh-model-cache';
export const MODEL_CACHE_STORE = 'models';
export const MODEL_CACHE_KEY = 'detector-model';
export const RESULTS_STORE_KEY = 'poidh.detections.v1';

/**
 * content.ts — runs on ordinary webpages (all_urls, all frames).
 *
 * Responsibilities:
 *   - Watch for <img> elements and CSS background images via MutationObserver.
 *   - Downscale each candidate to a small canvas (max 512px) and send the
 *     resulting data URL to the service worker for inference.
 *   - Draw a small confidence badge on top of every analyzed image.
 *   - Never touch the network itself (audit gate enforced at build time).
 *
 * The content script deliberately imports NOTHING at runtime except types —
 * it is built as a standalone IIFE so it never shares chunks with the
 * service worker or popup.
 */

import type { ContentRequest, ContentResponse, DetectionResult, ModelStatus } from './types';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const MAX_CANVAS_DIM = 512; // downscale cap before sending to the SW
const BADGE_ATTR = 'data-poidh-badge';
const SKIP_ATTR = 'data-poidh-skip';
const PROCESSED_ATTR = 'data-poidh-processed';
const MIN_PIXELS = 64 * 64; // ignore tiny images (icons, tracking pixels)
const SEND_DEBOUNCE_MS = 250; // batch rapid DOM mutations
const REANALYZE_COOLDOWN_MS = 10_000; // don't resend the same src more often

interface Candidate {
  element: HTMLElement | HTMLImageElement;
  src: string;
  label: string;
  width?: number;
  height?: number;
}

const pending = new Map<string, Candidate>(); // src -> candidate awaiting send
const lastSent = new Map<string, number>(); // src -> last send timestamp
const resultsBySrc = new Map<string, DetectionResult>(); // src -> last result
let sendTimer: ReturnType<typeof setTimeout> | null = null;

// ---------------------------------------------------------------------------
// Image discovery
// ---------------------------------------------------------------------------

function srcOf(img: HTMLImageElement): string {
  // Prefer the "real" resource; fall back to currentSrc for srcset/picture.
  return img.currentSrc || img.src || '';
}

/** Queue a single <img> for analysis (all the eligibility checks). */
function queueImg(img: HTMLImageElement): void {
  if (img.hasAttribute(SKIP_ATTR) || img.hasAttribute(BADGE_ATTR) || img.hasAttribute(PROCESSED_ATTR)) return;
  const src = srcOf(img);
  if (!src) return;
  const isHttp = src.startsWith('http:') || src.startsWith('https:');
  if (!isHttp && !src.startsWith('data:')) return; // skip blob:, chrome:, etc.
  // Skip already-analyzed sources within cooldown (handles src swaps).
  const last = lastSent.get(src) ?? 0;
  if (Date.now() - last < REANALYZE_COOLDOWN_MS) return;
  const rect = img.getBoundingClientRect();
  if (rect.width * rect.height < MIN_PIXELS) return;
  if (!img.complete && !img.naturalWidth) {
    // Not loaded yet. Loading does NOT mutate src/srcset, so the observer
    // won't re-fire — attach a one-shot listener to queue it when ready.
    const rescan = (): void => {
      img.removeEventListener('load', rescan);
      img.removeEventListener('error', rescan);
      queueImg(img);
    };
    img.addEventListener('load', rescan);
    img.addEventListener('error', rescan);
    return;
  }
  queueCandidate({
    element: img,
    src,
    label: img.alt || img.title || src.slice(0, 80),
    width: img.naturalWidth || undefined,
    height: img.naturalHeight || undefined,
  });
}

function collectFromRoot(root: ParentNode): void {
  for (const img of Array.from(root.querySelectorAll('img'))) {
    queueImg(img);
  }
}

/** Queue a single element for background-image analysis. */
function queueBackground(el: HTMLElement): void {
  if (el.hasAttribute(SKIP_ATTR) || el.hasAttribute(BADGE_ATTR) || el.hasAttribute(PROCESSED_ATTR)) return;
  const bg = getComputedStyle(el).backgroundImage;
  if (!bg || bg === 'none') return;
  const m = bg.match(/url\(["']?([^"')]+)["']?\)/);
  if (!m) return;
  const src = m[1];
  if (!src.startsWith('http') && !src.startsWith('data:')) return;
  const last = lastSent.get(src) ?? 0;
  if (Date.now() - last < REANALYZE_COOLDOWN_MS) return;
  const rect = el.getBoundingClientRect();
  if (rect.width * rect.height < MIN_PIXELS) return;
  queueCandidate({ element: el, src, label: src.slice(0, 80) });
}

function collectBackgrounds(root: ParentNode): void {
  for (const el of Array.from(root.querySelectorAll('*'))) {
    if (el instanceof HTMLElement) queueBackground(el);
  }
}

// ---------------------------------------------------------------------------
// Queue + debounce
// ---------------------------------------------------------------------------

function queueCandidate(c: Candidate): void {
  if (!pending.has(c.src)) pending.set(c.src, c);
  if (sendTimer === null) {
    sendTimer = setTimeout(() => {
      sendTimer = null;
      void flush();
    }, SEND_DEBOUNCE_MS);
  }
}

async function flush(): Promise<void> {
  if (pending.size === 0) return;
  const items = Array.from(pending.values());
  pending.clear();
  for (const c of items) {
    lastSent.set(c.src, Date.now());
    try {
      const dataUrl = await downscaleToDataUrl(c.element, c.src, MAX_CANVAS_DIM);
      if (!dataUrl) continue;
      await sendForAnalysis(c, dataUrl);
    } catch {
      /* canvas taint or decode failure — skip quietly */
    }
  }
}

// ---------------------------------------------------------------------------
// Canvas downscale
// ---------------------------------------------------------------------------

function canvasOfImage(el: HTMLElement | HTMLImageElement, src: string): Promise<HTMLCanvasElement | null> {
  if (el instanceof HTMLImageElement) {
    const c = document.createElement('canvas');
    const scale = Math.min(1, MAX_CANVAS_DIM / Math.max(el.naturalWidth, el.naturalHeight));
    c.width = Math.max(1, Math.round(el.naturalWidth * scale));
    c.height = Math.max(1, Math.round(el.naturalHeight * scale));
    const ctx = c.getContext('2d');
    if (!ctx) return Promise.resolve(null);
    try {
      ctx.drawImage(el, 0, 0, c.width, c.height);
    } catch {
      return Promise.resolve(null); // tainted canvas (cross-origin without CORS) — skip
    }
    return Promise.resolve(c);
  }
  // CSS background: a bare element is not a CanvasImageSource, so load the
  // background URL into an Image and draw that (data: and same-origin URLs
  // decode fine; cross-origin will taint the canvas and be skipped).
  return (async () => {
    const img = new Image();
    img.src = src;
    try {
      await img.decode();
    } catch {
      return null; // broken/undecodable background
    }
    if (!img.naturalWidth || !img.naturalHeight) return null;
    const rect = el.getBoundingClientRect();
    if (rect.width < 8 || rect.height < 8) return null;
    const scale = Math.min(1, MAX_CANVAS_DIM / Math.max(img.naturalWidth, img.naturalHeight));
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(img.naturalWidth * scale));
    c.height = Math.max(1, Math.round(img.naturalHeight * scale));
    const ctx = c.getContext('2d');
    if (!ctx) return null;
    try {
      ctx.drawImage(img, 0, 0, c.width, c.height);
    } catch {
      return null;
    }
    return c;
  })();
}

async function downscaleToDataUrl(el: HTMLElement | HTMLImageElement, src: string, maxDim: number): Promise<string | null> {
  const c = await canvasOfImage(el, src);
  if (!c) return null;
  const isPng = c.toDataURL('image/png').length < c.toDataURL('image/jpeg', 0.85).length * 0.6;
  const fmt = isPng ? 'image/png' : 'image/jpeg';
  const quality = fmt === 'image/jpeg' ? 0.85 : undefined;
  return c.toDataURL(fmt, quality);
}

// ---------------------------------------------------------------------------
// Messaging
// ---------------------------------------------------------------------------

async function sendForAnalysis(c: Candidate, dataUrl: string): Promise<void> {
  const msg: ContentRequest = {
    type: 'ANALYZE',
    id: stableId(c.src),
    imageDataUrl: dataUrl,
    label: c.label,
    src: c.src,
    width: c.width,
    height: c.height,
  };
  const resp = (await chrome.runtime.sendMessage(msg)) as ContentResponse | undefined;
  if (!resp) return;
  if (resp.ok) {
    resultsBySrc.set(c.src, resp.result);
    drawBadge(c.element, resp.result);
  }
  // On failure we leave the image unbadged; it will be retried on the next
  // DOM mutation after the cooldown expires.
}

/** Stable id per image URL within this tab (no hashing lib needed). */
function stableId(src: string): string {
  let h = 5381;
  for (let i = 0; i < src.length; i++) h = ((h << 5) + h + src.charCodeAt(i)) >>> 0;
  return `img-${h.toString(36)}`;
}

// ---------------------------------------------------------------------------
// Badge overlay
// ---------------------------------------------------------------------------

const badgeStyles: Partial<CSSStyleDeclaration> = {
  position: 'absolute',
  top: '4px',
  right: '4px',
  zIndex: '2147483647',
  padding: '2px 6px',
  borderRadius: '8px',
  font: '600 11px/1.3 system-ui, sans-serif',
  color: '#ffffff',
  background: 'rgba(0,0,0,0.78)',
  pointerEvents: 'none',
  boxShadow: '0 1px 3px rgba(0,0,0,0.4)',
};

function drawBadge(el: HTMLElement | HTMLImageElement, result: DetectionResult): void {
  if (el.hasAttribute(BADGE_ATTR)) return;
  const wrap = ensureWrapper(el);
  if (!wrap) return;
  const badge = document.createElement('span');
  badge.setAttribute(BADGE_ATTR, '');
  badge.setAttribute('aria-hidden', 'true');
  const pct = Math.round(result.score * 100);
  const label = result.error ? 'ERR' : `AI ${pct}%`;
  badge.textContent = label;
  Object.assign(badge.style, badgeStyles);
  if (result.score >= 0.7) badge.style.background = 'rgba(180,30,30,0.85)';
  else if (result.score <= 0.3) badge.style.background = 'rgba(20,120,60,0.85)';
  wrap.appendChild(badge);
  el.setAttribute(PROCESSED_ATTR, '');
}

/** Wrap a replaced/absolutely-positioned element so the badge can sit on top
 *  without disturbing page layout. Falls back to sibling insertion. */
function ensureWrapper(el: HTMLElement | HTMLImageElement): HTMLElement | null {
  const style = getComputedStyle(el);
  const positioned = style.position === 'absolute' || style.position === 'relative' || style.position === 'fixed';
  if (!positioned) {
    // Give the element a containing block; a wrapper works for both <img>
    // and CSS-background elements (e.g. a div with background-image).
    if (el.parentElement) {
      const wrap = document.createElement('span');
      wrap.style.cssText = 'position:relative;display:inline-block;line-height:0;';
      wrap.setAttribute(BADGE_ATTR, ''); // never re-analyze our own wrapper
      el.parentElement.insertBefore(wrap, el);
      wrap.appendChild(el);
      return wrap;
    }
    return null;
  }
  return el;
}

// ---------------------------------------------------------------------------
// MutationObserver
// ---------------------------------------------------------------------------

function handleMutations(mutations: MutationRecord[]): void {
  for (const m of mutations) {
    if (m.type === 'childList') {
      for (const node of Array.from(m.addedNodes)) {
        if (node.nodeType === Node.ELEMENT_NODE) {
          const el = node as HTMLElement;
          // Descendants of the added subtree…
          collectFromRoot(el);
          collectBackgrounds(el);
          // …and the added element ITSELF (a bare <img> or a div with a
          // background-image appended directly is common in SPAs/lazy-load).
          if (el instanceof HTMLImageElement) {
            queueImg(el);
          } else {
            queueBackground(el);
          }
        }
      }
    } else if (m.type === 'attributes' && m.target instanceof HTMLImageElement) {
      const img = m.target;
      if (m.attributeName === 'src' || m.attributeName === 'srcset') {
        img.removeAttribute(PROCESSED_ATTR);
        queueImg(img);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------

function init(): void {
  collectFromRoot(document);
  collectBackgrounds(document);

  const observer = new MutationObserver(handleMutations);
  observer.observe(document.documentElement, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ['src', 'srcset', 'style'],
  });

  // Re-draw badges from the previous session cache (if the SW restarted).
  void (async () => {
    try {
      const status = (await chrome.runtime.sendMessage({ type: 'MODEL_STATUS' })) as ModelStatus | undefined;
      if (status?.state === 'missing' || status?.state === 'unavailable') {
        console.warn('[poidh] model not ready:', status.message ?? '');
      }
    } catch {
      /* SW not reachable yet — badges will appear once it warms up */
    }
  })();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init, { once: true });
} else {
  init();
}

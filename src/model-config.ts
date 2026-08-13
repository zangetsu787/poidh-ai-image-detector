/**
 * Model configuration.
 *
 * The model artifact lives at src/assets/model.onnx and is bundled into the
 * extension (dist/assets/model-*.onnx). At first startup the service worker
 * copies it into IndexedDB; after that the extension NEVER touches the
 * network — every inference reads the cached bytes.
 *
 * For development you may instead point MODEL_URL at a remote ONNX file: it
 * will be fetched ONCE during bootstrap (only via src/bootstrap-model.ts, the
 * single network-whitelisted module) and cached in IndexedDB. Remove MODEL_URL
 * (or leave it empty) for a fully offline build.
 *
 * IMPORTANT: src/assets/model.onnx is git-ignored (see .gitignore `*.onnx`).
 * Reproducing from source therefore requires either the model artifact present
 * at build time or a reachable MODEL_URL at first run — both are documented in
 * README.md. No benchmark hashes are hardcoded anywhere.
 */
export const MODEL_CONFIG = {
  /** One-time remote fetch URL, or '' to use the bundled asset only. */
  MODEL_URL: '',
  /** Name of the bundled asset under src/assets (must exist at build time). */
  BUNDLED_MODEL: 'model.onnx',
  /** Input size expected by the classifier. */
  INPUT_SIZE: 224,
  /** RGB normalization (ImageNet-ish mean/std). */
  MEAN: [0.485, 0.456, 0.406] as const,
  STD: [0.229, 0.224, 0.225] as const,
  /** Probability above which a score is "calibrated"/confident. */
  CALIBRATION_THRESHOLD: 0.7,
  /** Cap on how many images a single tab can queue. */
  MAX_QUEUE: 200,
  /** ONNX Runtime execution provider preference: 'wasm' (default) or 'webgpu'. */
  EP: 'wasm',
  /** Number of inference threads. MUST stay 1: SharedArrayBuffer is blocked on
   *  chrome-extension:// pages, so multi-threaded WASM cannot initialize. */
  NUM_THREADS: 1,
} as const;

export type ExecutionProvider = 'wasm' | 'webgpu';

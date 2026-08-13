import { defineConfig } from 'vite';
import { resolve } from 'node:path';
import { copyFileSync, mkdirSync, existsSync, readFileSync, renameSync, rmdirSync } from 'node:fs';

const ORT_WASM_FILES = [
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.jsep.wasm',
  'ort-wasm-simd-threaded.jsep.mjs',
  'ort-wasm-simd-threaded.mjs',
];

/** Copies onnxruntime-web WASM artifacts from node_modules into dist/ort so the
 *  extension resolves them via chrome.runtime.getURL('ort/...') — never CDN. */
function copyOrtWasm() {
  return {
    name: 'copy-ort-wasm',
    closeBundle() {
      const src = resolve(__dirname, 'node_modules/onnxruntime-web/dist');
      const dest = resolve(__dirname, 'dist/ort');
      mkdirSync(dest, { recursive: true });
      for (const f of ORT_WASM_FILES) {
        try {
          copyFileSync(resolve(src, f), resolve(dest, f));
        } catch {
          /* file may not exist in this ORT build — skip */
        }
      }
      // The manifest lives at the repo root; copy it into dist so dist/ is a
      // complete loadable extension directory (Chrome requires manifest.json
      // beside the bundle for --load-extension / "load unpacked").
      copyFileSync(resolve(__dirname, 'manifest.json'), resolve(dest, '..', 'manifest.json'));
      // Static offscreen.html lives at src/; copy beside the bundle so
      // chrome.offscreen.createDocument({url:'offscreen.html'}) resolves.
      copyFileSync(resolve(__dirname, 'src/offscreen.html'), resolve(dest, '..', 'offscreen.html'));
      // Vite emits the popup HTML under dist/src/ (input path is src/popup.html);
      // the manifest references popup.html at the extension root, so move it.
      const nested = resolve(__dirname, 'dist/src/popup.html');
      const flat = resolve(__dirname, 'dist/popup.html');
      if (existsSync(nested)) {
        renameSync(nested, flat);
        try {
          rmdirSync(resolve(__dirname, 'dist/src'));
        } catch {
          /* ignore */
        }
      }
    },
  };
}

/** Emits src/assets/model.onnx into the bundle as assets/model.onnx when it
 *  exists. Absent model files must NOT fail the build (scaffold builds
 *  without the artifact; runtime bootstrap reports "model missing"). */
function emitModelAsset() {
  return {
    name: 'emit-model-asset',
    generateBundle() {
      const p = resolve(__dirname, 'src/assets/model.onnx');
      if (existsSync(p)) {
        this.emitFile({ type: 'asset', fileName: 'assets/model.onnx', source: readFileSync(p) });
        console.log('[vite:emit-model-asset] bundled src/assets/model.onnx -> dist/assets/model.onnx');
      } else {
        console.warn('[vite:emit-model-asset] src/assets/model.onnx not found — extension will report "model missing" until the artifact is added and the extension is reloaded.');
      }
    },
  };
}

/**
 * Pass 1: background service worker + popup, as ES modules.
 * MV3 supports "type": "module" service workers (Chrome 92+; we require 124+),
 * and the popup loads popup.js via <script type="module">. ES format allows
 * shared chunks (inference core) between the two entries.
 */
export default defineConfig({
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    target: 'es2022',
    sourcemap: false,
    minify: 'esbuild',
    modulePreload: { polyfill: false },
    rollupOptions: {
      input: {
        background: resolve(__dirname, 'src/sw.ts'),
        offscreen: resolve(__dirname, 'src/offscreen.ts'),
        popup: resolve(__dirname, 'src/popup.html'),
      },
      output: {
        entryFileNames: (chunk) =>
          chunk.name === 'popup' ? 'popup.js' : chunk.name === 'offscreen' ? 'offscreen.js' : '[name].js',
        chunkFileNames: 'chunks/[name]-[hash].js',
        assetFileNames: 'assets/[name]-[hash][extname]',
        format: 'es',
      },
    },
  },
  plugins: [copyOrtWasm(), emitModelAsset()],
});

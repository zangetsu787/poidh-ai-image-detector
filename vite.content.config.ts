import { defineConfig } from 'vite';
import { resolve } from 'node:path';

/**
 * Pass 2: content script. MV3 content scripts cannot be ES modules, so this is
 * built as a single self-contained IIFE file (no shared chunks, no imports of
 * the ORT core — it only talks to the service worker over messages).
 *
 * Runs after the main build (see package.json "build" script) into the same
 * dist/ without emptying it.
 */
export default defineConfig({
  build: {
    outDir: 'dist',
    emptyOutDir: false,
    target: 'es2022',
    sourcemap: false,
    minify: 'esbuild',
    rollupOptions: {
      input: {
        content: resolve(__dirname, 'src/content.ts'),
      },
      output: {
        entryFileNames: 'content.js',
        format: 'iife',
      },
    },
  },
  plugins: [],
});

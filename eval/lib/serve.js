// eval/lib/serve.js
// Tiny dependency-free static file server used to serve the benchmark gallery
// and its images over http://127.0.0.1:<port>. (<all_urls> content script
// does not match file:// without an explicit grant, so we serve over http.)
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';

function contentType(p) {
  const ext = path.extname(p).toLowerCase();
  const map = {
    '.html': 'text/html; charset=utf-8',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.gif': 'image/gif',
    '.webp': 'image/webp',
    '.bmp': 'image/bmp',
    '.json': 'application/json',
    '.js': 'text/javascript',
    '.css': 'text/css',
  };
  return map[ext] || 'application/octet-stream';
}

// rootDir: directory the gallery images live in.
// indexHtml: optional in-memory HTML returned for "/" (the gallery page).
// Returns the http.Server (already listening on 127.0.0.1:<port>).
export function createServer({ rootDir, port = 8123, indexHtml = null } = {}) {
  const resolvedRoot = path.resolve(rootDir);
  const server = http.createServer((req, res) => {
    let p;
    try {
      const url = new URL(req.url, `http://127.0.0.1:${port}`);
      p = decodeURIComponent(url.pathname);
    } catch {
      res.writeHead(400);
      res.end('bad request');
      return;
    }

    if (p === '/' || p === '') {
      if (indexHtml != null) {
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
        res.end(indexHtml);
        return;
      }
      p = '/index.html';
    }

    // avoid noisy 404s for the browser's automatic favicon request
    if (p === '/favicon.ico') {
      res.writeHead(204);
      res.end();
      return;
    }

    const filePath = path.join(resolvedRoot, p);
    // guard against path traversal
    if (!filePath.startsWith(resolvedRoot)) {
      res.writeHead(403);
      res.end('forbidden');
      return;
    }
    if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
      res.writeHead(404);
      res.end('not found');
      return;
    }
    res.writeHead(200, { 'Content-Type': contentType(filePath) });
    res.end(fs.readFileSync(filePath));
  });
  server.listen(port, '127.0.0.1');
  return server;
}

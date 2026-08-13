// eval/make-samples.mjs
// Generate tiny, neutral, dependency-free solid-color PNGs (no external libs —
// uses only node:zlib). Used to populate eval/sample-images/ with 2 'real' and
// 2 'ai' labeled files for the harness self-test. The colors are arbitrary;
// the bundled dummy model ignores them and emits meaningless scores.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

export function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, 'ascii');
  const body = Buffer.concat([typeBuf, data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body), 0);
  return Buffer.concat([len, body, crc]);
}

// pixels: Uint8Array length w*h*4 (RGBA)
export function encodePng(width, height, pixels) {
  const sig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // color type 6 = RGBA
  ihdr[10] = 0; // compression
  ihdr[11] = 0; // filter
  ihdr[12] = 0; // interlace

  const stride = width * 4;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0; // filter type 0 (none)
    pixels.subarray(y * stride, y * stride + stride).forEach((v, i) => {
      raw[y * (stride + 1) + 1 + i] = v;
    });
  }
  const idat = zlib.deflateSync(raw);

  return Buffer.concat([
    sig,
    chunk('IHDR', ihdr),
    chunk('IDAT', idat),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

// Build a solid-color RGBA PNG buffer. color = [r,g,b] or [r,g,b,a].
export function solidPng(width, height, color) {
  const [r, g, b, a = 255] = color;
  const px = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    px[i * 4] = r;
    px[i * 4 + 1] = g;
    px[i * 4 + 2] = b;
    px[i * 4 + 3] = a;
  }
  return encodePng(width, height, px);
}

// Run only when executed directly (node eval/make-samples.mjs).
const isMain =
  process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1]);
if (isMain) {
  const dir = path.resolve('eval/sample-images');
  fs.mkdirSync(dir, { recursive: true });
  const specs = [
    ['real-1.png', [34, 102, 204]], // blue
    ['real-2.png', [34, 170, 85]], // green
    ['ai-1.png', [204, 51, 51]], // red
    ['ai-2.png', [221, 136, 51]], // orange
  ];
  for (const [name, color] of specs) {
    fs.writeFileSync(path.join(dir, name), solidPng(256, 256, color));
  }
  console.log('wrote', specs.map((s) => s[0]).join(', '));
}

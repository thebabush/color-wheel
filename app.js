const K = new Uint8Array([40,102,185,160,251,255,226,43,123,218,167,38,151,31,38,162]);
const N = 13329972;

const zone   = document.getElementById('zone');
const grid   = document.getElementById('grid');
const status = document.getElementById('status');

let engine = null;

function setStatus(s) { status.textContent = s; }

function colorFor(v) {
  // Map [0, 1] → hue 0 (red) … 130 (green). Saturated, mid-light.
  const h = Math.max(0, Math.min(1, v)) * 130;
  return `hsl(${h.toFixed(0)}, 78%, 55%)`;
}

async function fetchAndUnpack(url) {
  const r = await fetch(url, { cache: 'force-cache' });
  if (!r.ok) throw new Error(`fetch ${url}: ${r.status}`);
  const total = N || +r.headers.get('content-length') || 0;
  const reader = r.body.getReader();
  const buf = new Uint8Array(total);
  let off = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf.set(value, off);
    off += value.length;
    if (total) setStatus(`${((off / total) * 100).toFixed(0)}%`);
  }
  // De-mask in place.
  for (let i = 0; i < buf.length; i++) buf[i] ^= K[i % K.length];
  return buf.buffer;
}

async function boot() {
  try {
    // Vendored runtime lives next to the page.
    tflite.setWasmPath(new URL('vendor/', location.href).toString());
    setStatus('0%');
    const ab = await fetchAndUnpack('weights.bin');
    setStatus('•');
    engine = await tflite.loadTFLiteModel(ab);
    setStatus('');
  } catch (e) {
    setStatus('✕');
    console.error(e);
  }
}

function preprocess(bitmap) {
  const c = document.createElement('canvas');
  c.width = 224;
  c.height = 224;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  // Center-crop the shorter side, then resize 224×224 (canvas does bilinear).
  const s = Math.min(bitmap.width, bitmap.height);
  const sx = (bitmap.width  - s) / 2;
  const sy = (bitmap.height - s) / 2;
  ctx.drawImage(bitmap, sx, sy, s, s, 0, 0, 224, 224);
  const data = ctx.getImageData(0, 0, 224, 224).data;
  const arr = new Float32Array(224 * 224 * 3);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
    arr[j]     = data[i]     / 127.5 - 1;
    arr[j + 1] = data[i + 1] / 127.5 - 1;
    arr[j + 2] = data[i + 2] / 127.5 - 1;
  }
  return tf.tensor4d(arr, [1, 224, 224, 3]);
}

async function run(bitmap) {
  const t = preprocess(bitmap);
  let out;
  try {
    out = engine.predict(t);
    const v = (await out.data())[0];
    return v;
  } finally {
    t.dispose();
    if (out) out.dispose();
  }
}

// Render a small JPEG thumbnail from the decoded ImageBitmap so we don't
// pin the full-size original via an object URL — that's what makes the page
// feel slow once a hundred images are on screen.
async function makeThumb(bitmap, maxSide = 480, quality = 0.9) {
  const w = bitmap.width, h = bitmap.height;
  const s = Math.min(1, maxSide / Math.max(w, h));
  const tw = Math.max(1, Math.round(w * s));
  const th = Math.max(1, Math.round(h * s));
  const c = document.createElement('canvas');
  c.width = tw; c.height = th;
  c.getContext('2d').drawImage(bitmap, 0, 0, tw, th);
  const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', quality));
  return URL.createObjectURL(blob);
}

async function handleFile(file) {
  if (!file.type.startsWith('image/')) return;

  // Tile up front; the background colour acts as the placeholder until the
  // thumbnail is ready and the browser actually decodes it.
  const tile = document.createElement('div');
  tile.className = 'tile pending';
  const img = document.createElement('img');
  img.loading  = 'lazy';
  img.decoding = 'async';
  img.alt = '';
  const v = document.createElement('div');
  v.className = 'v';
  tile.appendChild(img);
  tile.appendChild(v);
  grid.prepend(tile);

  let thumbUrl;
  try {
    const bm = await createImageBitmap(file);
    const score = await run(bm);
    thumbUrl = await makeThumb(bm);
    bm.close?.();
    img.addEventListener(
      'load',
      () => URL.revokeObjectURL(thumbUrl),
      { once: true },
    );
    img.src = thumbUrl;
    const c = colorFor(score);
    tile.style.borderColor = c;
    v.style.color = c;
    v.textContent = score.toFixed(3);
    tile.classList.remove('pending');
  } catch (e) {
    if (thumbUrl) URL.revokeObjectURL(thumbUrl);
    v.style.color = '#e05555';
    v.textContent = 'err';
    tile.classList.remove('pending');
    console.error(e);
  }
}

async function handleFiles(fileList) {
  const files = [...fileList].filter(f => f.type.startsWith('image/'));
  if (!files.length) return;
  zone.classList.remove('empty');
  // Process serially — running 50 inferences in parallel will OOM the WASM heap.
  for (const f of files) await handleFile(f);
}

// Recursively walk a dropped FileSystemEntry into a flat list of File objects.
function fileFromEntry(entry) {
  return new Promise((res, rej) => entry.file(res, rej));
}
async function collectFiles(entry) {
  if (entry.isFile) {
    try { return [await fileFromEntry(entry)]; }
    catch { return []; }
  }
  if (entry.isDirectory) {
    const reader = entry.createReader();
    const acc = [];
    // readEntries paginates; keep calling until a batch is empty.
    while (true) {
      const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
      if (batch.length === 0) break;
      for (const e of batch) acc.push(...await collectFiles(e));
    }
    return acc;
  }
  return [];
}
async function expandDrop(dt) {
  // Prefer DataTransfer.items so we can recurse into dropped directories.
  if (dt.items && dt.items.length) {
    const entries = [...dt.items]
      .filter(i => i.kind === 'file')
      .map(i => i.webkitGetAsEntry?.())
      .filter(Boolean);
    if (entries.length) {
      const out = [];
      for (const e of entries) out.push(...await collectFiles(e));
      if (out.length) return out;
    }
  }
  return [...(dt.files || [])];
}

['dragenter', 'dragover'].forEach(evt =>
  zone.addEventListener(evt, e => {
    e.preventDefault();
    zone.classList.add('over');
  }),
);
['dragleave', 'dragend', 'drop'].forEach(evt =>
  zone.addEventListener(evt, e => {
    e.preventDefault();
    zone.classList.remove('over');
  }),
);
zone.addEventListener('drop', async e => {
  if (!engine) return;
  const files = await expandDrop(e.dataTransfer);
  if (files.length) handleFiles(files);
});

// One-shot sort. Each click reorders the current grid by score; the next
// click flips direction. Re-sort isn't maintained — new uploads always land
// at the front (newest-first).
const sortBtn = document.getElementById('sort');
let sortDir = -1; // first click sorts high → low
sortBtn.addEventListener('click', e => {
  e.stopPropagation();
  const scored = [...grid.children]
    .filter(t => !t.classList.contains('pending'));
  scored.sort((a, b) => {
    const av = parseFloat(a.querySelector('.v')?.textContent) || 0;
    const bv = parseFloat(b.querySelector('.v')?.textContent) || 0;
    return (av - bv) * sortDir;
  });
  // appendChild on an existing child moves it; pending tiles stay where
  // they were (at the front, in newest-first order) since we don't touch them.
  for (const t of scored) grid.appendChild(t);
  sortDir *= -1;
});

// Click-to-pick fallback so it works on mobile.
zone.addEventListener('click', () => {
  if (!engine) return;
  const inp = document.createElement('input');
  inp.type = 'multiple' in HTMLInputElement.prototype ? 'file' : 'file';
  inp.type = 'file';
  inp.accept = 'image/*';
  inp.multiple = true;
  inp.style.display = 'none';
  inp.addEventListener('change', () => handleFiles(inp.files));
  document.body.appendChild(inp);
  inp.click();
  setTimeout(() => inp.remove(), 1000);
});

boot();

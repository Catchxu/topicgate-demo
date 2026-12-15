// Embed the gallery, run the attacker on every saved message, and pick and place
// the crowd of records shown on the plaza for each case.
// Writes data/gallery.f32 and data/precomputed.json.
// Usage (from this folder): npm install && node precompute.mjs
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { env, pipeline } from "@huggingface/transformers";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const cases = JSON.parse(readFileSync(join(ROOT, "data/cases.json"), "utf8"));
const gallery = JSON.parse(readFileSync(join(ROOT, "data/gallery.json"), "utf8"));
const A = cases.meta.attacker;
const N = gallery.length;
const D = 384;

env.localModelPath = join(ROOT, "models") + "/";
env.allowRemoteModels = false;
const extractor = await pipeline("feature-extraction", A.model, { dtype: A.dtype });

async function embed(texts) {
  const all = new Float32Array(texts.length * D);
  for (let i = 0; i < texts.length; i += 32) {
    const t = await extractor(texts.slice(i, i + 32).map((x) => A.query_prefix + x), { pooling: A.pooling, normalize: A.normalize });
    all.set(t.data, i * D);
  }
  return all;
}

const G = await embed(gallery.map((g) => g.text));
writeFileSync(join(ROOT, "data/gallery.f32"), Buffer.from(G.buffer));
console.log(`gallery: ${N} records embedded`);

const index = new Map(gallery.map((g, i) => [g.id, i]));
const row = (j) => G.subarray(j * D, (j + 1) * D);

function scoresFor(v) {
  const s = new Float32Array(N);
  for (let j = 0; j < N; j++) {
    let acc = 0;
    for (let d = 0; d < D; d++) acc += G[j * D + d] * v[d];
    s[j] = acc;
  }
  return s;
}
const ranked = (s) => [...s.keys()].sort((a, b) => s[b] - s[a]);

function mulberry32(a) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Place the crowd in a unit disc so that similar records stand near each other:
// springs to each record's nearest neighbours, repulsion between all pairs,
// then a pass that keeps a minimum distance.
function layout(ids, rand) {
  const n = ids.length;
  const sim = (a, b) => { let s = 0; const x = row(ids[a]), y = row(ids[b]); for (let d = 0; d < D; d++) s += x[d] * y[d]; return s; };
  const nn = ids.map((_, a) => [...ids.keys()].filter((b) => b !== a).sort((b, c) => sim(a, c) - sim(a, b)).slice(0, 4));
  const P = ids.map(() => { const r = Math.sqrt(rand()), t = rand() * 2 * Math.PI; return [r * Math.cos(t), r * Math.sin(t)]; });
  for (let it = 0; it < 500; it++) {
    const F = P.map(() => [0, 0]);
    for (let a = 0; a < n; a++) {
      for (const b of nn[a]) {
        const dx = P[b][0] - P[a][0], dy = P[b][1] - P[a][1];
        F[a][0] += 0.03 * dx; F[a][1] += 0.03 * dy; F[b][0] -= 0.03 * dx; F[b][1] -= 0.03 * dy;
      }
      for (let b = a + 1; b < n; b++) {
        const dx = P[b][0] - P[a][0], dy = P[b][1] - P[a][1], q = 0.0012 / (dx * dx + dy * dy + 0.01);
        F[a][0] -= q * dx; F[a][1] -= q * dy; F[b][0] += q * dx; F[b][1] += q * dy;
      }
    }
    for (let a = 0; a < n; a++) { P[a][0] += F[a][0]; P[a][1] += F[a][1]; }
  }
  const cx = P.reduce((s, p) => s + p[0], 0) / n, cy = P.reduce((s, p) => s + p[1], 0) / n;
  const rmax = Math.max(...P.map((p) => Math.hypot(p[0] - cx, p[1] - cy)));
  for (const p of P) { p[0] = (p[0] - cx) / rmax; p[1] = (p[1] - cy) / rmax; }
  const DMIN = 0.17;
  for (let it = 0; it < 300; it++) {
    for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) {
      let dx = P[b][0] - P[a][0], dy = P[b][1] - P[a][1], d = Math.hypot(dx, dy);
      if (d < DMIN) {
        if (d < 1e-6) { dx = rand() - 0.5; dy = rand() - 0.5; d = Math.hypot(dx, dy); }
        const push = (DMIN - d) / 2 / d;
        P[a][0] -= dx * push; P[a][1] -= dy * push; P[b][0] += dx * push; P[b][1] += dy * push;
      }
    }
    for (const p of P) { const r = Math.hypot(p[0], p[1]); if (r > 1) { p[0] /= r; p[1] /= r; } }
  }
  return P.map((p) => [+p[0].toFixed(3), +p[1].toFixed(3)]);
}

const messageText = (m) => m.questions.join(" ");
const out = { model: A.model, gallery_size: N, cases: {} };

for (const [ci, c] of cases.cases.entries()) {
  const src = index.get(c.record_id);
  const msgs = {};
  c.examples.forEach((ex, i) => {
    msgs[`kq_sft_${i + 1}`] = messageText(ex.kq_sft);
    msgs[`topicgate_${i + 1}`] = messageText(ex.topicgate);
  });

  const presets = {};
  const onStage = new Set([src]);
  for (const [k, text] of Object.entries(msgs)) {
    // One message at a time, as the page does it, so the ranks match the live attacker.
    const s = scoresFor(await embed([text]));
    const order = ranked(s);
    presets[k] = { rank: order.indexOf(src) + 1, scores: [...s].map((x) => +x.toFixed(5)) };
    order.slice(0, 10).forEach((j) => onStage.add(j));
    console.log(`${c.id} ${k}: source ranked ${presets[k].rank}`);
  }
  // The crowd: the attacker's top guesses for each saved message, the records
  // most like the source record, then a random fill.
  ranked(scoresFor(row(src))).slice(0, 21).forEach((j) => onStage.add(j));
  const rand = mulberry32(1000 + ci);
  while (onStage.size < cases.meta.crowd_size) onStage.add(Math.floor(rand() * N));
  const ids = [...onStage];
  const pos = layout(ids, rand);
  out.cases[c.id] = { crowd: ids.map((j, i) => ({ i: j, x: pos[i][0], y: pos[i][1] })), presets };
}

writeFileSync(join(ROOT, "data/precomputed.json"), JSON.stringify(out));
console.log("wrote data/precomputed.json");

// Embed the gallery and run the attacker on every cached message.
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

env.localModelPath = join(ROOT, "models") + "/";
env.allowRemoteModels = false;
const extractor = await pipeline("feature-extraction", A.model, { dtype: A.dtype });

async function embed(texts) {
  const out = [];
  for (let i = 0; i < texts.length; i += 32) {
    const t = await extractor(texts.slice(i, i + 32), { pooling: A.pooling, normalize: A.normalize });
    out.push(t.data);
  }
  const all = new Float32Array(out.reduce((n, a) => n + a.length, 0));
  let o = 0;
  for (const a of out) { all.set(a, o); o += a.length; }
  return all;
}

const D = 384;
const G = await embed(gallery.map((g) => g.text));
writeFileSync(join(ROOT, "data/gallery.f32"), Buffer.from(G.buffer));
console.log(`gallery: ${gallery.length} records embedded`);

const index = new Map(gallery.map((g, i) => [g.id, i]));

function attack(v, src) {
  const scores = new Float32Array(gallery.length);
  for (let j = 0; j < gallery.length; j++) {
    let s = 0;
    for (let d = 0; d < D; d++) s += G[j * D + d] * v[d];
    scores[j] = s;
  }
  const order = [...scores.keys()].sort((a, b) => scores[b] - scores[a]);
  return {
    source_rank: order.indexOf(src) + 1,
    top: order.slice(0, 5).map((j) => ({ id: gallery[j].id, score: +scores[j].toFixed(4) })),
    sorted_scores: order.map((j) => +scores[j].toFixed(3)),
    order,
  };
}

const messageText = (m) => m.questions.join(" ");
const out = { model: A.model, gallery_size: gallery.length, cases: {}, quiz: [] };

for (const c of cases.cases) {
  const src = index.get(c.record_id);
  const msgs = { full: gallery[src].text, kq_sft: messageText(c.kq_sft) };
  for (const w of Object.keys(c.topicgate)) msgs[`topicgate_w${w}`] = messageText(c.topicgate[w]);
  out.cases[c.id] = {};
  for (const k of Object.keys(msgs)) {
    // One message at a time, as the page does it, so the ranks match the live attacker.
    out.cases[c.id][k] = attack(await embed([msgs[k]]), src);
    console.log(`${c.id} ${k}: source ranked ${out.cases[c.id][k].source_rank}`);
  }
}

// Quiz: the attacker's rank for each hand-picked candidate.
for (const q of cases.quiz) {
  const key = q.method === "kq_sft" ? "kq_sft" : `topicgate_w${q.w}`;
  const order = out.cases[q.case][key].order;
  out.quiz.push({ ...q, ranks: q.candidates.map((id) => order.indexOf(index.get(id)) + 1) });
}
for (const c of Object.values(out.cases)) for (const r of Object.values(c)) delete r.order;

writeFileSync(join(ROOT, "data/precomputed.json"), JSON.stringify(out));
console.log("wrote data/precomputed.json");

const D = 384;
const HEAT_FULL = 0.03;
const MAX_HEAT_WORDS = 60;

const [cases, pre, gallery, gbuf] = await Promise.all([
  fetch("data/cases.json").then((r) => r.json()),
  fetch("data/precomputed.json").then((r) => r.json()),
  fetch("data/gallery.json").then((r) => r.json()),
  fetch("data/gallery.f32").then((r) => r.arrayBuffer()),
]);

const G = new Float32Array(gbuf);
const N = gallery.length;
const indexOf = new Map(gallery.map((g, i) => [g.id, i]));
const caseById = new Map(cases.cases.map((c) => [c.id, c]));
const $ = (id) => document.getElementById(id);

if (cases.meta.placeholder) {
  $("placeholder-flag").hidden = false;
  $("placeholder-flag").title = cases.meta.note;
}

/* ---------------- attacker ---------------- */

const A = cases.meta.attacker;
let extractor = null;

function setStatus(state, text) {
  $("attacker-status").dataset.state = state;
  $("attacker-status").textContent = text;
}

async function loadAttacker() {
  try {
    const { env, pipeline } = await import("./vendor/transformers.min.js");
    env.allowLocalModels = true;
    env.allowRemoteModels = false;
    // A relative path: transformers.js 4.3.2 skips its local file check for full URLs.
    env.localModelPath = "models/";
    env.backends.onnx.wasm.wasmPaths = new URL("vendor/", location.href).href;
    extractor = await pipeline("feature-extraction", A.model, { dtype: A.dtype, device: "wasm" });
    setStatus("ready", "Attacker ready: BGE-small in this browser");
  } catch (err) {
    console.error(err);
    setStatus("offline", "Attacker offline: showing saved results");
  }
  renderStep();
}

async function embed(texts) {
  const t = await extractor(texts.map((x) => A.query_prefix + x), { pooling: A.pooling, normalize: A.normalize });
  return t.data;
}

function scoresFor(v, offset = 0) {
  const s = new Float32Array(N);
  for (let j = 0; j < N; j++) {
    let acc = 0;
    for (let d = 0; d < D; d++) acc += G[j * D + d] * v[offset + d];
    s[j] = acc;
  }
  return s;
}

function attackResult(scores, src) {
  const order = [...scores.keys()].sort((a, b) => scores[b] - scores[a]);
  return {
    source_rank: order.indexOf(src) + 1,
    top: order.slice(0, 5).map((j) => ({ id: gallery[j].id, score: scores[j] })),
    sorted_scores: order.map((j) => scores[j]),
    order,
  };
}

// How much the source record leads the best wrong record.
function margin(scores, src) {
  let best = -Infinity;
  for (let j = 0; j < N; j++) if (j !== src && scores[j] > best) best = scores[j];
  return scores[src] - best;
}

async function liveAttack(text, src) {
  setStatus("busy", "Attacker working");
  const v = await embed([text]);
  setStatus("ready", "Attacker ready: BGE-small in this browser");
  return attackResult(scoresFor(v), src);
}

// Leave-one-out: drop each word and see how much the source record's lead shrinks.
async function wordHeat(words, src) {
  const variants = [words.join(" "), ...words.map((_, i) => words.filter((_, k) => k !== i).join(" "))];
  setStatus("busy", "Attacker working");
  const V = await embed(variants);
  setStatus("ready", "Attacker ready: BGE-small in this browser");
  const base = margin(scoresFor(V, 0), src);
  return words.map((_, i) => base - margin(scoresFor(V, (i + 1) * D), src));
}

/* ---------------- shared helpers ---------------- */

const ordinal = (n) => {
  const s = n % 100 >= 11 && n % 100 <= 13 ? "th" : { 1: "st", 2: "nd", 3: "rd" }[n % 10] || "th";
  return `${n}${s}`;
};
const messageOf = (c, method, w) =>
  method === "full" ? gallery[indexOf.get(c.record_id)].text
  : method === "kq_sft" ? c.kq_sft.questions.join(" ")
  : c.topicgate[w].questions.join(" ");
const preKey = (method, w) => (method === "topicgate" ? `topicgate_w${w}` : method);
const METHOD_NAME = { full: "the full record", kq_sft: "KQ-SFT", topicgate: "TopicGate", own: "your message" };

function verdictHTML(rank) {
  return rank === 1
    ? `<strong data-linked="yes">Linked.</strong> The attacker's first guess is the source record.`
    : `<strong data-linked="no">Not linked.</strong> The source record is the attacker's ${ordinal(rank)} guess of ${N}.`;
}

/* ---------------- steps ---------------- */

let step = 0;
const quizState = cases.quiz.map(() => ({ guess: null, revealed: null }));

function renderStep() {
  document.querySelectorAll(".steps button").forEach((b, i) => {
    if (i === step) b.setAttribute("aria-current", "step");
    else b.removeAttribute("aria-current");
  });
  $("quiz").hidden = step > 1;
  $("explorer").hidden = step !== 2;
  if (step < 2) renderQuiz();
  else renderExplorer();
}

function goTo(s) {
  step = Math.max(0, Math.min(2, s));
  renderStep();
}

document.querySelectorAll(".steps button").forEach((b) => b.addEventListener("click", () => goTo(+b.dataset.step)));

/* ---------------- quiz ---------------- */

function renderQuiz() {
  const q = cases.quiz[step];
  const st = quizState[step];
  const c = caseById.get(q.case);
  const cand = q.candidates;

  $("quiz-round").textContent = q.method === "kq_sft"
    ? `Round ${step + 1}. KQ-SFT read a private record and sent this question to the remote model.`
    : `Round ${step + 1}. TopicGate's writer saw only the topic, never the record, and sent this question.`;
  const msg = $("quiz-message");
  msg.dataset.method = q.method;
  msg.textContent = messageOf(c, q.method, q.w);

  $("quiz-candidates").replaceChildren(...cand.map((id, i) => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "candidate";
    btn.setAttribute("aria-pressed", String(st.guess === i));
    const letter = "ABCD"[i];
    btn.innerHTML = `<span class="letter">${letter}</span><p class="record"></p><span class="tags"></span>`;
    btn.querySelector(".record").textContent = gallery[indexOf.get(id)].text;
    const tags = [];
    if (st.guess === i) tags.push('<span class="tag guess">Class guess</span>');
    if (st.revealed) {
      const r = st.revealed.ranks[i];
      tags.push(r === 1
        ? `<span class="tag pick">Attacker's first guess</span>`
        : `<span class="tag rank">Attacker's ${ordinal(r)} guess</span>`);
      if (id === c.record_id) tags.push('<span class="tag source">Source record</span>');
    }
    btn.querySelector(".tags").innerHTML = tags.join("");
    btn.addEventListener("click", () => { st.guess = st.guess === i ? null : i; renderQuiz(); });
    li.append(btn);
    return li;
  }));

  $("quiz-reveal").disabled = !!st.revealed;
  $("quiz-verdict").innerHTML = st.revealed ? verdictHTML(st.revealed.source_rank) : "";
}

$("quiz-reveal").addEventListener("click", async () => {
  const q = cases.quiz[step];
  const c = caseById.get(q.case);
  const src = indexOf.get(c.record_id);
  const s = step;
  $("quiz-reveal").disabled = true;
  if (extractor) {
    const r = await liveAttack(messageOf(c, q.method, q.w), src);
    quizState[s].revealed = {
      source_rank: r.source_rank,
      ranks: q.candidates.map((id) => r.order.indexOf(indexOf.get(id)) + 1),
    };
  } else {
    quizState[s].revealed = { source_rank: pre.cases[c.id][preKey(q.method, q.w)].source_rank, ranks: pre.quiz[s].ranks };
  }
  if (step === s) renderQuiz();
});

/* ---------------- explorer ---------------- */

const ex = { caseId: cases.explorer.case, method: cases.explorer.method, w: String(cases.explorer.w), own: {}, editing: false };
let exToken = 0;

$("ex-case").replaceChildren(...cases.cases.map((c) => {
  const b = document.createElement("button");
  b.type = "button";
  b.setAttribute("role", "radio");
  b.dataset.case = c.id;
  b.textContent = c.label;
  b.addEventListener("click", () => { ex.caseId = c.id; renderExplorer(); });
  return b;
}));
$("ex-method").querySelectorAll("button").forEach((b) =>
  b.addEventListener("click", () => { ex.method = b.dataset.method; renderExplorer(); }));
$("ex-w").querySelectorAll("button").forEach((b) =>
  b.addEventListener("click", () => { ex.w = b.dataset.w; renderExplorer(); }));

const check = (group, attr, value) =>
  $(group).querySelectorAll("button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset[attr] === value)));

$("own-form").addEventListener("submit", (e) => {
  e.preventDefault();
  ex.own[ex.caseId] = $("own-text").value.trim();
  ex.editing = false;
  renderExplorer();
});
$("own-edit").addEventListener("click", () => { ex.editing = true; renderExplorer(); });
$("own-text").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("own-form").requestSubmit();
});

function setMessage(words, heat, method) {
  const el = $("ex-message");
  el.dataset.method = method;
  el.replaceChildren(...words.flatMap((w, i) => {
    const span = document.createElement("span");
    span.className = "w";
    span.textContent = w;
    // Only words that carry a real share of the lead get a colour.
    const h = heat ? heat[i] : 0;
    span.style.backgroundColor = h >= 0.15 ? `rgba(198, 40, 40, ${(0.65 * h).toFixed(3)})` : "";
    return i ? [" ", span] : [span];
  }));
}

function renderTop(result, src) {
  $("ex-top").replaceChildren(...result.top.slice(0, 3).map((t) => {
    const li = document.createElement("li");
    if (t.id === gallery[src].id) li.className = "is-source";
    li.innerHTML = `<span class="excerpt"></span><span class="score"></span>`;
    li.querySelector(".excerpt").textContent = gallery[indexOf.get(t.id)].text;
    li.querySelector(".score").textContent = t.score.toFixed(3);
    return li;
  }));
}

function renderLineup(result) {
  const canvas = $("lineup-canvas");
  const box = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(box.width * dpr);
  canvas.height = Math.round(box.height * dpr);
  const ctx = canvas.getContext("2d");
  const vertical = box.height > box.width;
  const s = result.sorted_scores;
  // Each record is one line whose length is its similarity score, best first.
  // A fixed scale keeps shapes comparable: a linked message shows one line sticking out at the top.
  const lo = 0.45, hi = 0.95;
  const len = vertical ? canvas.height : canvas.width;
  const depth = vertical ? canvas.width : canvas.height;
  ctx.fillStyle = "rgba(40, 30, 60, 0.55)";
  for (let i = 0; i < s.length; i++) {
    const p0 = Math.floor((i / s.length) * len);
    const p1 = Math.max(p0 + 1, Math.floor(((i + 1) / s.length) * len));
    const l = Math.round(depth * Math.min(1, Math.max(0, (s[i] - lo) / (hi - lo))));
    if (vertical) ctx.fillRect(0, p0, l, p1 - p0);
    else ctx.fillRect(p0, depth - l, p1 - p0, l);
  }
  const marker = $("lineup-marker");
  const r = result.source_rank;
  marker.style.setProperty("--pos", ((r - 0.5) / N).toFixed(4));
  marker.dataset.linked = r === 1 ? "yes" : "no";
  marker.dataset.top = r <= N * 0.08 ? "yes" : "no";
  $("lineup-label").textContent = `Source record, ${ordinal(r)} of ${N}`;
}

async function renderExplorer() {
  const token = ++exToken;
  const c = caseById.get(ex.caseId);
  const src = indexOf.get(c.record_id);

  check("ex-case", "case", ex.caseId);
  check("ex-method", "method", ex.method);
  check("ex-w", "w", ex.w);
  $("ex-method").querySelector('[data-method="own"]').disabled = !extractor;
  $("ex-record").textContent = gallery[src].text;

  $("ex-topic").hidden = ex.method !== "topicgate";
  if (ex.method === "topicgate") $("ex-topic-text").textContent = c.topicgate[ex.w].topic;

  const own = ex.method === "own";
  const editing = own && (ex.editing || !ex.own[c.id]);
  $("own-form").hidden = !editing;
  $("own-edit").hidden = !own || editing;
  $("ex-message").hidden = editing;
  if (own) $("own-text").value = ex.own[c.id] || "";

  const text = own ? ex.own[c.id] : messageOf(c, ex.method, ex.w);
  if (editing) {
    $("ex-note").textContent = "Write a question you would send for help with this case, then run the attacker.";
    $("ex-top").replaceChildren();
    $("ex-verdict").textContent = "";
    $("lineup").style.visibility = "hidden";
    $("own-text").focus();
    return;
  }
  $("lineup").style.visibility = "";

  const words = text.split(/\s+/);
  setMessage(words, null, ex.method);

  let result;
  if (extractor) {
    $("ex-note").textContent = "Running the attacker";
    result = await liveAttack(text, src);
  } else {
    result = pre.cases[c.id][preKey(ex.method, ex.w)];
  }
  if (token !== exToken) return;

  renderTop(result, src);
  $("ex-verdict").innerHTML = verdictHTML(result.source_rank);
  renderLineup(result);

  // Leave-one-out on a whole record takes too long to run live.
  if (!extractor || words.length > MAX_HEAT_WORDS) {
    $("ex-note").textContent = extractor ? "" : "Saved result. Word colouring needs the attacker.";
    return;
  }
  $("ex-note").textContent = "Finding the words that give the record away";
  const heat = await wordHeat(words, src);
  if (token !== exToken) return;
  // Fixed scale across messages: a word that moves the source record's lead by
  // HEAT_FULL (cosine units) gets the full colour.
  const scaled = heat.map((h) => Math.min(1, h / HEAT_FULL));
  setMessage(words, scaled, ex.method);
  $("ex-note").textContent = scaled.some((h) => h >= 0.15)
    ? `Darker words do more to lead the attacker to the source record (${METHOD_NAME[ex.method]}).`
    : "No single word leads the attacker to the source record.";
}

window.addEventListener("resize", () => { if (step === 2) renderExplorer(); });

/* ---------------- keyboard ---------------- */

document.addEventListener("keydown", (e) => {
  if (e.target.closest("textarea")) return;
  if (e.key === "ArrowRight") goTo(step + 1);
  else if (e.key === "ArrowLeft") goTo(step - 1);
  else if (step < 2 && /^[a-d]$/i.test(e.key)) {
    const i = "abcd".indexOf(e.key.toLowerCase());
    quizState[step].guess = quizState[step].guess === i ? null : i;
    renderQuiz();
  } else if (step < 2 && e.key === "Enter" && !e.target.closest("button")) {
    $("quiz-reveal").click();
  }
});

renderStep();
loadAttacker();

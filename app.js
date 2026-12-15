const D = 384;
const LINE = 0.79; // where the message leaves the device, as a share of the scene width; matches --line in styles.css
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;

const LAMP = [255, 194, 71];
const ALARM = [255, 90, 79];
const VIOLET = [157, 140, 255];
const PAPER = [244, 241, 255];
const NIGHT = [20, 18, 58];
const GREEN = [95, 211, 141];

const $ = (id) => document.getElementById(id);

const [cases, pre, gallery, gbuf] = await Promise.all([
  fetch("data/cases.json").then((r) => r.json()),
  fetch("data/precomputed.json").then((r) => r.json()),
  fetch("data/gallery.json").then((r) => r.json()),
  fetch("data/gallery.f32").then((r) => r.arrayBuffer()),
  document.fonts.load('700 16px "Atkinson"'),
]);

const G = new Float32Array(gbuf);
const N = gallery.length;
const indexOf = new Map(gallery.map((g, i) => [g.id, i]));
const wanted = new URLSearchParams(location.search).get("case");
const CASE = cases.cases.find((x) => x.id === wanted) || cases.cases[0];
const SRC = indexOf.get(CASE.record_id);

/* ---------------- attacker ---------------- */

const A = cases.meta.attacker;
let extractor = null;
let attackerState = "loading"; // "loading", "ready" or "offline"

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
    attackerState = "ready";
    setStatus("ready", "Attacker ready: BGE-small in this browser");
  } catch (err) {
    console.error(err);
    attackerState = "offline";
    setStatus("offline", "Attacker offline: showing saved results");
  }
  renderConsole();
}

// Cosine similarity of the message to every record the attacker holds.
async function attack(text, presetKey) {
  let scores;
  if (extractor) {
    setStatus("busy", "Attacker working");
    const t = await extractor([A.query_prefix + text], { pooling: A.pooling, normalize: A.normalize });
    setStatus("ready", "Attacker ready: BGE-small in this browser");
    scores = new Float32Array(N);
    for (let j = 0; j < N; j++) {
      let acc = 0;
      for (let d = 0; d < D; d++) acc += G[j * D + d] * t.data[d];
      scores[j] = acc;
    }
  } else {
    scores = Float32Array.from(pre.cases[CASE.id].presets[presetKey].scores);
  }
  const order = [...scores.keys()].sort((a, b) => scores[b] - scores[a]);
  return { scores, order, rank: order.indexOf(SRC) + 1 };
}

/* ---------------- the crowd ---------------- */

function describe(text) {
  const first = text.split(/(?<=[.?!])\s/)[0];
  const m = first.match(/^(?:An?|The)\s+(.+?),?\s+(?=(?:presents|comes|is|was|with|who|has|had|undergoes|complains|develops|arrives|visits|returns)\b)/);
  const who = m ? m[1] : "Patient";
  const age = /(\d+)[- ]year[- ]old/.exec(first);
  const baby = /(month|week|day)s?[- ]old|newborn|neonate|infant/.test(first);
  return {
    who: who[0].toUpperCase() + who.slice(1),
    rest: m ? first.slice(m[0].length) : first,
    years: age ? +age[1] : baby ? 0 : 40,
  };
}

function hslToRgb(h, s, l) {
  const a = s * Math.min(l, 1 - l);
  const f = (n) => { const k = (n + h / 30) % 12; return Math.round(255 * (l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)))); };
  return [f(0), f(8), f(4)];
}

function makeFigure(gi, x, y) {
  const d = describe(gallery[gi].text);
  const h = Math.imul(gi + 1, 2654435761) >>> 0;
  return {
    gi, x, y, who: d.who, rest: d.rest, isSource: gi === SRC,
    size: d.years < 3 ? 0.5 : d.years < 13 ? 0.68 : d.years < 18 ? 0.86 : 1,
    body: hslToRgb(232 + (h % 30), 0.34, 0.36 + ((h >>> 5) % 10) / 100),
    head: d.years >= 65 ? [176, 172, 205] : hslToRgb(232 + (h % 30), 0.3, 0.5 + ((h >>> 9) % 8) / 100),
    phase: (h % 628) / 100, speed: 0.7 + ((h >>> 3) % 50) / 100,
    b: 0, target: 0, shown: false, fade: 1,
  };
}

let crowd = pre.cases[CASE.id].crowd.map((p) => makeFigure(p.i, p.x, p.y));
const byDepth = () => crowd.sort((a, b) => a.y - b.y);
byDepth();
const sourceFig = () => crowd.find((f) => f.isSource);

// The attacker's top guesses must be on the plaza: a guess that is not there
// takes the place of the figure that looks least like the message.
function bringOnStage(res) {
  const top = res.order.slice(0, 3);
  const keep = new Set(res.order.slice(0, 12));
  for (const gi of top) {
    if (crowd.some((f) => f.gi === gi)) continue;
    let victim = null;
    for (const f of crowd) {
      if (f.isSource || keep.has(f.gi)) continue;
      if (!victim || res.scores[f.gi] < res.scores[victim.gi]) victim = f;
    }
    Object.assign(victim, makeFigure(gi, victim.x, victim.y), { fade: 0 });
  }
}

// Brightness of a figure: how far its score is above the gallery median, on the way to the best score.
function setTargets(res) {
  const sorted = Float32Array.from(res.scores).sort();
  const med = sorted[N >> 1], max = sorted[N - 1];
  for (const f of crowd) f.target = Math.max(0, (res.scores[f.gi] - med) / (max - med)) ** 2;
}

/* ---------------- scene ---------------- */

const canvas = $("scene");
const ctx = canvas.getContext("2d");
let W = 0, H = 0, g = null;

const beam = { alpha: 0, x: 0, y: 0, r: 0.4, red: 0 };
// face: how the remote LLM looks: "idle", "search", "devil" (found), "think" (close) or "dizzy" (lost).
// reply: the mark on the answer that came back to the patient: "ok" or "vague".
const fx = { plane: null, chips: [], gateGlow: 0, screenGlow: 0, found: 0, face: "idle", faceAt: 0, reply: null };
const stars = Array.from({ length: 70 }, (_, i) => {
  const h = Math.imul(i + 7, 2246822519) >>> 0;
  return { x: (h % 1000) / 1000, y: ((h >>> 10) % 1000) / 1000 * 0.5, r: 0.4 + ((h >>> 20) % 10) / 12, p: (h % 628) / 100 };
});

function resize() {
  const box = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  W = box.width; H = box.height;
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const u = H / 100, base = 0.54 * H;
  g = {
    u, rem: parseFloat(getComputedStyle(document.documentElement).fontSize),
    cx: 0.365 * W, cy: 0.5 * H, rx: 0.305 * W, ry: 0.26 * H, lineX: LINE * W,
    gate: { x: 0.745 * W, y: 0.52 * H },
    robot: { x: 0.895 * W, base, head: base - 18.5 * u },
    lamp: { x: 0.895 * W, y: base - 31 * u },
  };
}
new ResizeObserver(resize).observe(canvas);
resize();

const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const mix = (a, b, t) => [0, 1, 2].map((i) => Math.round(a[i] + (b[i] - a[i]) * t));
const pos = (f) => ({ x: g.cx + f.x * g.rx, y: g.cy + f.y * g.ry });
const figK = (f) => (H * 0.088 / 24.5) * (0.84 + 0.14 * (f.y + 1)) * f.size;
const headOf = (f) => { const p = pos(f); return { x: p.x, y: p.y - 24 * figK(f) }; };

function drawBackground(now) {
  const sky = ctx.createLinearGradient(0, 0, 0, H);
  sky.addColorStop(0, "#14123a");
  sky.addColorStop(1, "#1f1b57");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, W, H);

  for (const s of stars) {
    const tw = REDUCED ? 0.6 : 0.45 + 0.35 * Math.sin(now * 0.0012 + s.p);
    ctx.fillStyle = rgba(PAPER, tw * 0.7);
    ctx.beginPath();
    ctx.arc(s.x * W, s.y * H, s.r * g.u * 0.22, 0, 2 * Math.PI);
    ctx.fill();
  }

  // The plaza.
  ctx.save();
  ctx.translate(g.cx, g.cy);
  ctx.scale(1, g.ry / g.rx);
  const ground = ctx.createRadialGradient(0, 0, g.rx * 0.1, 0, 0, g.rx * 1.12);
  ground.addColorStop(0, "#35307a");
  ground.addColorStop(1, "#231f5c");
  ctx.fillStyle = ground;
  ctx.beginPath(); ctx.arc(0, 0, g.rx * 1.12, 0, 2 * Math.PI); ctx.fill();
  ctx.strokeStyle = rgba(PAPER, 0.07);
  ctx.lineWidth = 1.5;
  for (const r of [0.45, 0.8, 1.12]) { ctx.beginPath(); ctx.arc(0, 0, g.rx * r, 0, 2 * Math.PI); ctx.stroke(); }
  ctx.restore();

  // The line the message crosses.
  ctx.strokeStyle = rgba(PAPER, 0.4);
  ctx.lineWidth = 2;
  ctx.setLineDash([g.u * 1.6, g.u * 1.3]);
  ctx.beginPath(); ctx.moveTo(g.lineX, 0); ctx.lineTo(g.lineX, H); ctx.stroke();
  ctx.setLineDash([]);
}

function label(text, x, y, size, color, align = "center", weight = 500) {
  ctx.font = `${weight} ${size}px Atkinson, sans-serif`;
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillStyle = color;
  ctx.fillText(text, x, y);
}

// A name tag over a head; turns red when the patient is found.
function tag(x, y, text) {
  const size = 0.75 * g.rem;
  ctx.font = `700 ${size}px Atkinson, sans-serif`;
  const w = ctx.measureText(text).width + 1.1 * g.rem;
  ctx.fillStyle = "rgba(20,18,58,0.8)";
  ctx.beginPath(); ctx.roundRect(x - w / 2, y - 1.45 * g.rem, w, 1.1 * g.rem, 0.55 * g.rem); ctx.fill();
  label(text, x, y - 0.87 * g.rem, size, rgba(mix(VIOLET, ALARM, fx.found), 1), "center", 700);
}

// The mark an answer carries: a tick when it helps, a question mark when the message was too vague.
function drawMark(mark, x, y, r, alpha = 1) {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.fillStyle = rgba(mark === "ok" ? GREEN : LAMP, 1);
  ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill();
  ctx.strokeStyle = ctx.fillStyle = rgba(NIGHT, 1);
  if (mark === "ok") {
    ctx.lineWidth = 0.24 * r; ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.beginPath(); ctx.moveTo(x - 0.45 * r, y + 0.02 * r); ctx.lineTo(x - 0.1 * r, y + 0.36 * r); ctx.lineTo(x + 0.48 * r, y - 0.34 * r); ctx.stroke();
  } else {
    label("?", x, y + 0.08 * r, 1.4 * r, rgba(NIGHT, 1), "center", 800);
  }
  ctx.restore();
}

function drawGate() {
  const { x, y } = g.gate, u = g.u, w = 4.2 * u, h = 13 * u;
  const active = state.mode === "tg";
  const c = rgba(VIOLET, active ? 1 : 0.35);
  ctx.save();
  if (fx.gateGlow > 0.01) { ctx.shadowColor = rgba(VIOLET, 0.9); ctx.shadowBlur = 30 * fx.gateGlow; }
  const fill = ctx.createLinearGradient(x - w, 0, x + w, 0);
  fill.addColorStop(0, rgba(VIOLET, 0.05 + 0.3 * fx.gateGlow));
  fill.addColorStop(1, rgba(VIOLET, 0.22 + 0.4 * fx.gateGlow));
  ctx.fillStyle = fill;
  ctx.strokeStyle = c;
  ctx.lineWidth = 0.7 * u;
  ctx.beginPath();
  ctx.moveTo(x - w, y);
  ctx.lineTo(x - w, y - h + w);
  ctx.arc(x, y - h + w, w, Math.PI, 0);
  ctx.lineTo(x + w, y);
  ctx.fill(); ctx.stroke();
  ctx.restore();
  label("Topic gate", x, y + 0.9 * g.rem, 0.8 * g.rem, c, "center", 700);
  if (active) label(`1 topic, up to ${example().topicgate.w} words`, x, y + 2 * g.rem, 0.75 * g.rem, rgba(PAPER, 0.8));
}

/* The remote LLM: a robot with a screen for a face. It answers the question
   and, with the lamp on its antenna, searches the records it holds. */

function stroke(points, width) {
  ctx.lineWidth = width * g.u; ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.beginPath();
  points.forEach(([x, y], i) => (i ? ctx.lineTo(x * g.u, y * g.u) : ctx.moveTo(x * g.u, y * g.u)));
  ctx.stroke();
}

function eyes(lookX, lookY) {
  const u = g.u;
  for (const s of [-1, 1]) {
    ctx.fillStyle = rgba(PAPER, 1);
    ctx.beginPath(); ctx.arc(s * 3.4 * u, -1.1 * u, 1.7 * u, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = rgba(NIGHT, 1);
    ctx.beginPath(); ctx.arc((s * 3.4 + lookX) * u, (-1.1 + lookY) * u, 0.85 * u, 0, 2 * Math.PI); ctx.fill();
  }
}

function star(x, y, r) {
  ctx.fillStyle = rgba(LAMP, 1);
  ctx.beginPath();
  for (let i = 0; i < 10; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? 0.45 * r : r;
    ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a));
  }
  ctx.closePath(); ctx.fill();
}

// The face, drawn on the screen in head coordinates (one unit is g.u).
function drawFace(now) {
  const u = g.u;
  ctx.strokeStyle = rgba(PAPER, 1);
  ctx.fillStyle = rgba(PAPER, 1);
  switch (fx.face) {
    case "idle": {
      const blink = !REDUCED && now % 4200 < 140;
      for (const s of [-1, 1]) {
        ctx.beginPath(); ctx.roundRect((s * 3.4 - 0.9) * u, (blink ? -1.3 : -2.4) * u, 1.8 * u, (blink ? 0.4 : 2.6) * u, 0.9 * u); ctx.fill();
      }
      ctx.lineWidth = 0.6 * u; ctx.lineCap = "round";
      ctx.beginPath(); ctx.arc(0, 1.1 * u, 2.2 * u, 0.2 * Math.PI, 0.8 * Math.PI); ctx.stroke();
      break;
    }
    case "search":
      // The eyes follow the searchlight.
      eyes(Math.max(-1, Math.min(1, beam.x)) * 0.75, 0.2);
      ctx.strokeStyle = rgba(PAPER, 1);
      stroke([[-1.2, 2.9], [1.2, 2.9]], 0.6);
      break;
    case "think":
      eyes(0.6, -0.7);
      ctx.strokeStyle = rgba(PAPER, 1);
      stroke([[-4.8, -3.8], [-2.2, -3.8]], 0.55);
      ctx.beginPath(); ctx.moveTo(2.2 * u, -3.7 * u); ctx.quadraticCurveTo(3.5 * u, -5.5 * u, 4.9 * u, -4.1 * u); ctx.stroke();
      stroke([[-0.6, 3.1], [2.2, 2.5]], 0.6);
      break;
    case "dizzy": {
      const spin = REDUCED ? 0 : now * 0.008;
      ctx.lineWidth = 0.42 * u;
      for (const s of [-1, 1]) {
        ctx.beginPath();
        for (let i = 0; i <= 40; i++) {
          const t = i / 40, a = t * 5 * Math.PI + s * spin, r = (0.1 + 1.65 * t) * u;
          ctx.lineTo(s * 3.4 * u + r * Math.cos(a), -1.1 * u + r * Math.sin(a));
        }
        ctx.stroke();
      }
      ctx.lineWidth = 0.55 * u;
      ctx.beginPath(); ctx.moveTo(-2.6 * u, 3 * u);
      for (let i = 0; i < 4; i++) ctx.quadraticCurveTo((-2.6 + 0.65 * (2 * i + 1)) * u, (i % 2 ? 3.7 : 2.3) * u, (-2.6 + 1.3 * (i + 1)) * u, 3 * u);
      ctx.stroke();
      break;
    }
    case "devil": {
      ctx.strokeStyle = ctx.fillStyle = rgba(NIGHT, 1);
      stroke([[-5, -4.1], [-1.5, -2.5]], 0.8);
      stroke([[5, -4.1], [1.5, -2.5]], 0.8);
      for (const s of [-1, 1]) { ctx.beginPath(); ctx.arc(s * 3.1 * u, -1.6 * u, 1.15 * u, 0, Math.PI); ctx.fill(); }
      ctx.beginPath();
      ctx.moveTo(-4.2 * u, 1.3 * u);
      ctx.quadraticCurveTo(0, 5.6 * u, 4.2 * u, 1.3 * u);
      ctx.quadraticCurveTo(0, 2.6 * u, -4.2 * u, 1.3 * u);
      ctx.fill();
      ctx.fillStyle = rgba(PAPER, 1);
      for (const s of [-1, 1]) {
        ctx.beginPath(); ctx.moveTo(s * 1 * u, 1.95 * u); ctx.lineTo(s * 2 * u, 1.85 * u); ctx.lineTo(s * 1.5 * u, 3 * u); ctx.closePath(); ctx.fill();
      }
      break;
    }
  }
}

function drawRobot(now) {
  const { x, base, head: hy } = g.robot, u = g.u, hw = 20 * u, hh = 15 * u;
  const face = fx.face, dt = now - fx.faceAt;
  const shell = "#2a2670";
  const edge = face === "devil" ? rgba(ALARM, 0.95) : rgba(PAPER, 0.3);

  ctx.fillStyle = "rgba(0,0,0,0.3)";
  ctx.beginPath(); ctx.ellipse(x, base, 9 * u, 2 * u, 0, 0, 2 * Math.PI); ctx.fill();
  ctx.fillStyle = shell; ctx.strokeStyle = edge; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.roundRect(x - 6 * u, base - 9 * u, 12 * u, 8.6 * u, 2.4 * u); ctx.fill(); ctx.stroke();
  ctx.fillRect(x - 1.6 * u, base - 11.4 * u, 3.2 * u, 2.6 * u);

  // The antenna and its lamp, where the searchlight starts.
  ctx.strokeStyle = rgba(PAPER, 0.3); ctx.lineWidth = 0.6 * u;
  ctx.beginPath(); ctx.moveTo(x, hy - hh / 2); ctx.lineTo(x, g.lamp.y); ctx.stroke();
  const col = mix(LAMP, ALARM, beam.red);
  ctx.save();
  ctx.shadowColor = rgba(col, 0.9); ctx.shadowBlur = 26 * beam.alpha;
  ctx.fillStyle = rgba(col, 0.25 + 0.75 * beam.alpha);
  ctx.beginPath(); ctx.arc(g.lamp.x, g.lamp.y, 1.7 * u, 0, 2 * Math.PI); ctx.fill();
  ctx.restore();

  ctx.save();
  ctx.translate(x, hy);
  if (!REDUCED) {
    if (face === "devil") { const s = 1 + 0.2 * Math.sin(Math.min(1, dt / 380) * Math.PI); ctx.scale(s, s); }
    if (face === "think") ctx.rotate(-0.06 * Math.min(1, dt / 300));
    if (face === "dizzy") ctx.rotate(0.09 * Math.sin(now * 0.006));
  }
  if (face === "devil") {
    // Horns grow out of the head.
    const grow = REDUCED ? 1 : Math.min(1, dt / 260);
    ctx.fillStyle = rgba(ALARM, 1);
    for (const s of [-1, 1]) {
      const bx = s * (hw / 2 - 3.4 * u), by = -hh / 2 + u;
      ctx.beginPath();
      ctx.moveTo(bx - 2 * u, by);
      ctx.quadraticCurveTo(bx - s * 0.6 * u, by - 4 * u * grow, bx + s * 2.6 * u, by - 6.2 * u * grow);
      ctx.quadraticCurveTo(bx + s * 0.8 * u, by - 2.2 * u * grow, bx + 2 * u, by);
      ctx.closePath(); ctx.fill();
    }
  }
  ctx.fillStyle = shell; ctx.strokeStyle = edge; ctx.lineWidth = face === "devil" ? 2.5 : 1.5;
  ctx.beginPath(); ctx.roundRect(-hw / 2, -hh / 2, hw, hh, 3 * u); ctx.fill(); ctx.stroke();
  ctx.fillStyle = face === "devil" ? rgba(mix(ALARM, [120, 20, 40], 0.2), 1) : rgba(mix([13, 11, 42], PAPER, 0.3 * fx.screenGlow), 1);
  ctx.beginPath(); ctx.roundRect(-7.2 * u, -5.4 * u, 14.4 * u, 10.8 * u, 1.6 * u); ctx.fill();
  drawFace(now);
  if (face === "think") {
    // A hand under the chin.
    ctx.fillStyle = shell; ctx.strokeStyle = edge; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.roundRect(1.4 * u, 5.8 * u, 5.6 * u, 3.2 * u, 1.6 * u); ctx.fill(); ctx.stroke();
  }
  if (face === "dizzy") {
    const a0 = REDUCED ? 0 : now * 0.004;
    for (let i = 0; i < 3; i++) {
      const a = a0 + (i * 2 * Math.PI) / 3;
      star(Math.cos(a) * 9 * u, -hh / 2 - 1.8 * u + Math.sin(a) * 1.8 * u, 1.3 * u);
    }
  }
  ctx.restore();

  if (face === "think") {
    // A thought bubble with a question mark.
    const bob = REDUCED ? 0 : Math.sin(now * 0.004) * 0.5 * u;
    ctx.save();
    ctx.globalAlpha = REDUCED ? 1 : Math.min(1, dt / 300);
    ctx.fillStyle = rgba(PAPER, 0.95);
    for (const [dx, dy, r] of [[10.5, -8, 0.7], [12.2, -10.2, 1.1], [14.2, -14.4, 3.4]]) {
      ctx.beginPath(); ctx.arc(x + dx * u, hy + dy * u + bob, r * u, 0, 2 * Math.PI); ctx.fill();
    }
    label("?", x + 14.2 * u, hy - 14.1 * u + bob, 4.6 * u, rgba(NIGHT, 1), "center", 800);
    ctx.restore();
  }
  label("Remote LLM", x, base + 1.1 * g.rem, 0.8 * g.rem, rgba(PAPER, 0.85), "center", 700);
}

// Where the beam lands. A dizzy remote LLM cannot hold it still.
function beamAt(now) {
  const lost = fx.face === "dizzy" && !REDUCED;
  const dx = lost ? 0.16 * Math.sin(now * 0.0011) + 0.06 * Math.sin(now * 0.0029) : 0;
  const dy = lost ? 0.1 * Math.sin(now * 0.0017 + 1) : 0;
  return { x: g.cx + (beam.x + dx) * g.rx, y: g.cy + (beam.y + dy) * g.ry };
}

function drawSpot(now) {
  if (beam.alpha < 0.01) return;
  const { x: sx, y: sy } = beamAt(now), R = beam.r * g.rx;
  const col = mix(LAMP, ALARM, beam.red);
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.translate(sx, sy);
  ctx.scale(1, g.ry / g.rx);
  const spot = ctx.createRadialGradient(0, 0, 0, 0, 0, R);
  spot.addColorStop(0, rgba(col, 0.32 * beam.alpha));
  spot.addColorStop(0.75, rgba(col, 0.16 * beam.alpha));
  spot.addColorStop(1, rgba(col, 0));
  ctx.fillStyle = spot;
  ctx.beginPath(); ctx.arc(0, 0, R, 0, 2 * Math.PI); ctx.fill();
  ctx.restore();
}

function drawCone(now) {
  if (beam.alpha < 0.01) return;
  const { x: sx, y: sy } = beamAt(now);
  const dx = sx - g.lamp.x, dy = sy - g.lamp.y, len = Math.hypot(dx, dy);
  const px = -dy / len * beam.r * g.rx * 0.8, py = dx / len * beam.r * g.ry * 0.8;
  const col = mix(LAMP, ALARM, beam.red);
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  const cone = ctx.createLinearGradient(g.lamp.x, g.lamp.y, sx, sy);
  cone.addColorStop(0, rgba(col, 0.42 * beam.alpha));
  cone.addColorStop(1, rgba(col, 0.03 * beam.alpha));
  ctx.fillStyle = cone;
  ctx.beginPath();
  ctx.moveTo(g.lamp.x, g.lamp.y); ctx.lineTo(sx + px, sy + py); ctx.lineTo(sx - px, sy - py);
  ctx.closePath(); ctx.fill();
  ctx.restore();
}

function drawFigure(f, now, p = pos(f), k = figK(f)) {
  const sway = REDUCED ? 0 : Math.sin(now * 0.0013 * f.speed + f.phase) * 0.7 * k;
  const found = f.isSource ? fx.found : 0;
  const lit = mix(LAMP, ALARM, found);
  ctx.globalAlpha = f.fade;

  ctx.fillStyle = "rgba(0,0,0,0.3)";
  ctx.beginPath(); ctx.ellipse(p.x, p.y, 6.5 * k, 2 * k, 0, 0, 2 * Math.PI); ctx.fill();

  if (f.isSource) {
    const pulse = REDUCED ? 0 : 0.5 + 0.5 * Math.sin(now * 0.004);
    const ring = mix(VIOLET, ALARM, found);
    ctx.strokeStyle = rgba(ring, 1);
    ctx.lineWidth = 1.1 * k;
    ctx.beginPath(); ctx.ellipse(p.x, p.y, 10 * k, 3.4 * k, 0, 0, 2 * Math.PI); ctx.stroke();
    ctx.strokeStyle = rgba(ring, 0.5 * (1 - pulse));
    ctx.lineWidth = 0.6 * k;
    ctx.beginPath(); ctx.ellipse(p.x, p.y, (11 + 5 * pulse) * k, (3.7 + 1.7 * pulse) * k, 0, 0, 2 * Math.PI); ctx.stroke();
  }

  if (f.b > 0.03) {
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    const glow = ctx.createRadialGradient(p.x, p.y - 12 * k, 0, p.x, p.y - 12 * k, (16 + 14 * f.b) * k);
    glow.addColorStop(0, rgba(lit, 0.5 * f.b));
    glow.addColorStop(1, rgba(lit, 0));
    ctx.fillStyle = glow;
    ctx.fillRect(p.x - 32 * k, p.y - 44 * k, 64 * k, 64 * k);
    ctx.restore();
  }

  const t = Math.min(1, f.b * 1.15);
  ctx.fillStyle = rgba(mix(f.body, lit, t), 1);
  ctx.beginPath(); ctx.roundRect(p.x - 4.6 * k + sway * 0.35, p.y - 16.5 * k, 9.2 * k, 15.5 * k, 4.6 * k); ctx.fill();
  ctx.fillStyle = rgba(mix(f.head, mix(lit, PAPER, 0.35), t), 1);
  ctx.beginPath(); ctx.arc(p.x + sway, p.y - 20.3 * k, 4.1 * k, 0, 2 * Math.PI); ctx.fill();
  ctx.globalAlpha = 1;
}

function drawChip(c) {
  const u = g.rem, size = 0.8 * u;
  ctx.save();
  ctx.globalAlpha = c.alpha;
  ctx.translate(c.x, c.y);
  ctx.rotate(c.rot);
  ctx.font = `700 ${size}px Atkinson, sans-serif`;
  const w = ctx.measureText(c.text).width + 1.2 * u, h = 1.6 * u;
  ctx.fillStyle = c.topic ? rgba(VIOLET, 1) : rgba(mix([40, 36, 96], ALARM, c.hit), 0.95);
  ctx.strokeStyle = c.topic ? rgba(PAPER, 0.9) : rgba(PAPER, 0.45);
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.roundRect(-w / 2, -h / 2, w, h, h / 2); ctx.fill(); ctx.stroke();
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillStyle = c.topic ? "#14123a" : rgba(PAPER, 1);
  ctx.fillText(c.text, 0, 0.05 * u);
  ctx.restore();
}

function drawPlane(p) {
  const u = g.u;
  for (const [i, t] of p.trail.entries()) {
    ctx.fillStyle = rgba(PAPER, 0.5 * (i / p.trail.length) * p.alpha);
    ctx.beginPath(); ctx.arc(t.x, t.y, 0.28 * u, 0, 2 * Math.PI); ctx.fill();
  }
  ctx.save();
  ctx.globalAlpha = p.alpha;
  ctx.translate(p.x, p.y);
  ctx.rotate(p.angle);
  ctx.fillStyle = rgba(PAPER, 1);
  ctx.beginPath(); ctx.moveTo(2.6 * u, 0); ctx.lineTo(-2 * u, -1.5 * u); ctx.lineTo(-1 * u, 0); ctx.lineTo(-2 * u, 1.5 * u); ctx.closePath(); ctx.fill();
  ctx.fillStyle = rgba(mix(PAPER, [20, 18, 58], 0.3), 1);
  ctx.beginPath(); ctx.moveTo(2.6 * u, 0); ctx.lineTo(-1 * u, 0); ctx.lineTo(-1.3 * u, 1.9 * u); ctx.closePath(); ctx.fill();
  ctx.restore();
  if (p.mark) drawMark(p.mark, p.x, p.y - 3.4 * u, 0.7 * g.rem, p.alpha);
}

function frame(now) {
  for (const f of crowd) {
    const goal = f.shown ? f.target : 0;
    f.b += (goal - f.b) * (REDUCED ? 1 : 0.12);
    f.fade += (1 - f.fade) * (REDUCED ? 1 : 0.08);
  }
  drawBackground(now);
  drawGate();
  drawRobot(now);
  drawSpot(now);
  for (const f of crowd) drawFigure(f, now);
  const src = sourceFig(), h = headOf(src);
  tag(h.x, h.y, "the patient");
  if (fx.reply) drawMark(fx.reply, h.x + 4.1 * figK(src) + 1 * g.rem, h.y + 0.4 * g.rem, 0.85 * g.rem);
  drawCone(now);
  for (const c of fx.chips) drawChip(c);
  if (fx.plane) drawPlane(fx.plane);
  requestAnimationFrame(frame);
}

/* ---------------- animation helpers ---------------- */

let run = 0;
const easeInOut = (p) => (p < 0.5 ? 4 * p * p * p : 1 - (-2 * p + 2) ** 3 / 2);
const easeOut = (p) => 1 - (1 - p) ** 3;

// Resolves to false when a newer action has taken over.
function tween(token, ms, fn) {
  return new Promise((resolve) => {
    if (REDUCED) { fn(1); return resolve(token === run); }
    const t0 = performance.now();
    const step = (now) => {
      if (token !== run) return resolve(false);
      // A frame can carry a timestamp earlier than t0 when the attacker has kept the page busy.
      const p = Math.min(1, Math.max(0, (now - t0) / ms));
      fn(p);
      if (p < 1) requestAnimationFrame(step); else resolve(true);
    };
    requestAnimationFrame(step);
  });
}

// mark: the answer's mark on a plane flying back to the patient.
async function flyPlane(token, from, to, lift, ms, mark = null) {
  const ctrl = { x: (from.x + to.x) / 2, y: Math.min(from.y, to.y) - lift };
  const plane = { x: from.x, y: from.y, angle: 0, alpha: 1, trail: [], mark };
  fx.plane = plane;
  const ok = await tween(token, ms, (p) => {
    const e = easeInOut(p), q = 1 - e;
    const x = q * q * from.x + 2 * q * e * ctrl.x + e * e * to.x;
    const y = q * q * from.y + 2 * q * e * ctrl.y + e * e * to.y;
    plane.angle = Math.atan2(y - plane.y, x - plane.x) || plane.angle;
    plane.x = x; plane.y = y;
    plane.trail.push({ x, y });
    if (plane.trail.length > 26) plane.trail.shift();
    plane.alpha = p > 0.9 ? (1 - p) * 10 : 1;
  });
  if (fx.plane === plane) fx.plane = null;
  return ok;
}

// The record's details fly at the gate and bounce off; only the topic gets through.
async function throughGate(token) {
  const s = headOf(sourceFig()), u = g.u;
  const mouth = { x: g.gate.x - 5.5 * u, y: g.gate.y - 6 * u };
  const facts = [CASE.card.who, ...CASE.card.tags];
  const chips = facts.map((text, i) => ({ text, x: s.x, y: s.y, alpha: 0, rot: 0, hit: 0, topic: false, dy: (i - (facts.length - 1) / 2) * 1.9 * g.rem }));
  const topic = { text: example().topicgate.topic, x: s.x, y: s.y, alpha: 0, rot: 0, hit: 0, topic: true };
  fx.chips = [...chips, topic];

  const fly = chips.map((c, i) => (async () => {
    if (!(await tween(token, 120 * i, () => {}))) return false;
    if (!(await tween(token, 650, (p) => {
      const e = easeInOut(p);
      c.alpha = Math.min(1, p * 4);
      c.x = s.x + (mouth.x - s.x) * e;
      c.y = s.y - 3 * u + (mouth.y + c.dy - s.y + 3 * u) * e - Math.sin(p * Math.PI) * 5 * u;
    }))) return false;
    const x0 = c.x, y0 = c.y, spin = (i % 2 ? 1 : -1) * 0.5;
    return tween(token, 600, (p) => {
      c.hit = 1 - p;
      c.x = x0 - 9 * u * easeOut(p);
      c.y = y0 + 12 * u * p * p - 2 * u * Math.sin(p * Math.PI);
      c.rot = spin * p;
      c.alpha = 1 - p;
    });
  })());

  const pass = (async () => {
    if (!(await tween(token, 120 * chips.length + 200, () => {}))) return false;
    if (!(await tween(token, 700, (p) => {
      const e = easeInOut(p);
      topic.alpha = Math.min(1, p * 4);
      topic.x = s.x + (mouth.x - s.x) * e;
      topic.y = s.y - 3 * u + (mouth.y - s.y + 3 * u) * e - Math.sin(p * Math.PI) * 6 * u;
    }))) return false;
    const x0 = topic.x;
    return tween(token, 520, (p) => {
      fx.gateGlow = Math.sin(p * Math.PI);
      topic.x = x0 + (g.gate.x + 3 * u - x0) * easeInOut(p);
      topic.alpha = p > 0.75 ? (1 - p) * 4 : 1;
    });
  })();

  const done = await Promise.all([...fly, pass]);
  fx.chips = [];
  fx.gateGlow = 0;
  return done.every(Boolean);
}

/* ---------------- sending a message ---------------- */

// Each example pairs a TopicGate question with the KQ-SFT question for the same need.
// Blacked-out words are kept per example.
const state = { mode: "kq", ex: 0, blacked: CASE.examples.map(() => new Set()), own: "", sent: false };
const example = () => CASE.examples[state.ex];
const blacked = () => state.blacked[state.ex];

const plain = (w) => w.toLowerCase().replace(/[^a-z0-9-]/g, "");
const kq = CASE.examples.map((ex) => {
  const words = ex.kq_sft.questions.join(" ").split(/\s+/);
  // Words that belong to a key term: the remote model needs them to give a useful answer.
  const key = words.map(() => false);
  for (const term of ex.kq_sft.key_terms) {
    const t = term.split(/\s+/).map(plain);
    for (let i = 0; i + t.length <= words.length; i++) {
      if (t.every((x, k) => plain(words[i + k]) === x)) t.forEach((_, k) => { key[i + k] = true; });
    }
  }
  return { words, key };
});

function currentMessage() {
  const n = state.ex + 1;
  if (state.mode === "kq") {
    const { words, key } = kq[state.ex];
    const kept = words.filter((_, i) => !blacked().has(i));
    const lostKey = [...blacked()].some((i) => key[i]);
    return { text: kept.join(" "), key: blacked().size ? null : `kq_sft_${n}`, helps: example().kq_sft.answer_helps && !lostKey };
  }
  if (state.mode === "tg") {
    const m = example().topicgate;
    return { text: m.questions.join(" "), key: `topicgate_${n}`, helps: m.answer_helps };
  }
  return { text: state.own, key: null, helps: null };
}

const ordinal = (n) => {
  const s = n % 100 >= 11 && n % 100 <= 13 ? "th" : { 1: "st", 2: "nd", 3: "rd" }[n % 10] || "th";
  return `${n}${s}`;
};

function setFace(face) {
  fx.face = face;
  fx.faceAt = performance.now();
}

// Found is rank 1; up to rank 20 the remote LLM is close and thinking; beyond that it is lost.
const faceFor = (rank) => (rank === 1 ? "devil" : rank <= 20 ? "think" : "dizzy");
const markFor = (msg) => (msg.helps === null ? null : msg.helps ? "ok" : "vague");

function showReadout(res, msg) {
  const r = $("readout");
  if (!res) {
    setFace("idle");
    r.dataset.state = "idle";
    $("rank-num").textContent = "–";
    $("rank-of").textContent = "";
    $("verdict").textContent = msg;
    $("answer").textContent = "";
    $("guess-card").hidden = true;
    return;
  }
  const found = res.rank === 1;
  setFace(faceFor(res.rank));
  r.dataset.state = found ? "found" : "hidden";
  $("rank-num").textContent = ordinal(res.rank);
  $("rank-of").textContent = `guess of ${N}`;
  const others = res.rank - 1;
  $("verdict").innerHTML = found
    ? "<strong>Found.</strong> Its first guess is the patient."
    : `<strong>Hidden.</strong> ${others} other ${others === 1 ? "patient looks" : "patients look"} more like the message.`;
  $("answer").textContent = msg.helps === null ? "" : msg.helps ? "The remote model's answer helps." : "The message is now too vague: the answer no longer helps.";
  $("answer").dataset.helps = msg.helps === false ? "no" : "yes";
  const top = crowd.find((f) => f.gi === res.order[0]);
  $("guess-card").hidden = false;
  $("guess-card").dataset.found = found ? "yes" : "no";
  $("guess-title").textContent = found ? "Remote LLM's first guess: the patient" : "Remote LLM's first guess: someone else";
  $("guess-who").textContent = top.who;
  $("guess-rest").textContent = top.rest;
}

const spread = (rank) => (rank === 1 ? 0.15 : Math.min(0.78, 0.24 + 0.075 * Math.log2(rank)));

function clearStage(msg) {
  for (const f of crowd) f.shown = false;
  fx.found = 0;
  fx.reply = null;
  showReadout(null, msg);
  const a0 = beam.alpha, token = run;
  tween(token, 300, (p) => { beam.alpha = a0 * (1 - p); });
}

// Move the beam to the attacker's best guess and show the result.
async function settle(token, res, msg, quick) {
  const figure = (gi) => crowd.find((f) => f.gi === gi);
  const moveTo = (f, r, ms, red) => {
    const x0 = beam.x, y0 = beam.y, r0 = beam.r, red0 = beam.red, a0 = beam.alpha;
    return tween(token, ms, (p) => {
      const e = easeInOut(p);
      beam.x = x0 + (f.x - x0) * e; beam.y = y0 + (f.y - 0.05 - y0) * e;
      beam.r = r0 + (r - r0) * e; beam.red = red0 + (red - red0) * e;
      beam.alpha = a0 + (1 - a0) * e;
      fx.found = beam.red;
    });
  };
  const found = res.rank === 1, r = spread(res.rank);
  if (found) {
    if (!(await moveTo(sourceFig(), quick ? r : 0.3, quick ? 350 : 700, 0))) return false;
    showReadout(res, msg);
    return moveTo(sourceFig(), r, quick ? 200 : 450, 1);
  }
  if (!quick) {
    for (const gi of [res.order[2], res.order[1]]) {
      if (!(await moveTo(figure(gi), r, 520, 0))) return false;
    }
  }
  if (!(await moveTo(figure(res.order[0]), r, quick ? 400 : 600, 0))) return false;
  showReadout(res, msg);
  return true;
}

// skipSweep: another question was picked after a send, so the plaza is already lit.
async function send(skipSweep = false) {
  const msg = currentMessage();
  if (!msg.text) return;
  const token = ++run;
  state.sent = true;
  fx.chips = []; fx.plane = null; fx.reply = null;
  if (!skipSweep) clearStage("The message is on its way.");
  const attacking = attack(msg.text, msg.key);

  const screen = { x: g.robot.x, y: g.robot.head };
  if (state.mode === "tg") {
    if (!(await throughGate(token))) return;
    if (!(await flyPlane(token, { x: g.gate.x + 4 * g.u, y: g.gate.y - 6 * g.u }, screen, 9 * g.u, 700))) return;
  } else {
    if (!(await flyPlane(token, headOf(sourceFig()), screen, 24 * g.u, 1100))) return;
  }
  tween(token, 900, (p) => { fx.screenGlow = 1 - p; });
  const res = await attacking;
  if (token !== run) return;
  bringOnStage(res);
  setTargets(res);
  byDepth();
  if (!skipSweep && !(await sweep(token))) return;
  if (!(await settle(token, res, msg, skipSweep))) return;

  // The answer flies back to the patient.
  const mark = markFor(msg);
  if (!(await flyPlane(token, { x: g.robot.x - 10 * g.u, y: g.robot.head }, headOf(sourceFig()), 18 * g.u, 1100, mark))) return;
  fx.reply = mark;
}

// The searchlight sweeps the plaza; each record lights up as it passes.
async function sweep(token) {
  setFace("search");
  $("verdict").textContent = "The remote LLM is searching its records.";
  beam.red = 0; beam.r = 0.42; beam.x = 1; beam.y = -0.5;
  const path = [[1, -0.5], [-0.75, -0.35], [-0.6, 0.45], [0.7, 0.4], [0, 0]];
  for (let i = 1; i < path.length; i++) {
    const [x0, y0] = path[i - 1], [x1, y1] = path[i];
    if (!(await tween(token, 430, (p) => {
      const e = easeInOut(p);
      beam.alpha = Math.min(1, beam.alpha + 0.08);
      beam.x = x0 + (x1 - x0) * e; beam.y = y0 + (y1 - y0) * e;
      for (const f of crowd) if (Math.hypot(f.x - beam.x, f.y - beam.y) < beam.r * 1.15) f.shown = true;
    }))) return false;
  }
  for (const f of crowd) f.shown = true;
  return true;
}

// A live update without the flight: used when a word is blacked out.
async function update() {
  const msg = currentMessage();
  const token = ++run;
  fx.chips = []; fx.plane = null;
  if (!msg.text) { clearStage("Nothing left to send."); return; }
  const res = await attack(msg.text, msg.key);
  if (token !== run) return;
  bringOnStage(res);
  setTargets(res);
  byDepth();
  for (const f of crowd) f.shown = true;
  if (await settle(token, res, msg, true)) fx.reply = markFor(msg);
}

/* ---------------- console ---------------- */

const LEAD = {
  kq: "KQ-SFT reads the record and writes the question.",
  tg: "TopicGate lets one short topic through the gate:",
  own: "Write the question yourself. Can you get help and stay hidden?",
};

function renderConsole() {
  const live = !!extractor;
  $("mode").querySelectorAll("button").forEach((b) => {
    b.setAttribute("aria-checked", String(b.dataset.mode === state.mode));
    if (b.dataset.mode === "own") b.disabled = !live;
  });
  $("ex").querySelectorAll("button").forEach((b) => b.setAttribute("aria-checked", String(+b.dataset.ex === state.ex)));
  $("lead").textContent = LEAD[state.mode];
  $("knob").hidden = state.mode === "own";
  $("own-text").hidden = state.mode !== "own";
  $("message").hidden = state.mode === "own";
  $("reset").hidden = !(state.mode === "kq" && blacked().size);

  if (state.mode === "tg") {
    const tg = example().topicgate;
    const chip = document.createElement("b");
    chip.className = "topic";
    chip.textContent = tg.topic;
    $("lead").append(" ", chip);
    $("message").textContent = tg.questions.join(" ");
    $("hint").textContent = "The writer of this question never sees the record. Switch to KQ-SFT to see the same question written from the record.";
  } else if (state.mode === "kq") {
    const { words, key } = kq[state.ex];
    $("message").replaceChildren(...words.flatMap((w, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = key[i] ? "tile key" : "tile";
      b.textContent = w;
      b.disabled = !live;
      b.setAttribute("aria-pressed", String(blacked().has(i)));
      b.addEventListener("click", () => toggleWord(i, b));
      return i ? [" ", b] : [b];
    }));
    $("hint").textContent = {
      ready: "Click words to black them out. The remote model needs the underlined ones to answer.",
      loading: "The attacker is still loading. You can send now; blacking out words starts when it is ready.",
      offline: "Blacking out words needs the attacker, which did not load.",
    }[attackerState];
  } else {
    $("hint").textContent = "Press Enter to send.";
  }
}

function toggleWord(i, button) {
  if (blacked().has(i)) blacked().delete(i); else blacked().add(i);
  button.setAttribute("aria-pressed", String(blacked().has(i)));
  $("reset").hidden = !blacked().size;
  if (state.sent) update();
}

function setMode(mode) {
  if (mode === state.mode) return;
  state.mode = mode;
  state.sent = false;
  ++run;
  fx.chips = []; fx.plane = null;
  clearStage("Nothing sent yet.");
  renderConsole();
  if (mode === "own") $("own-text").focus();
}

$("mode").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
$("ex").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
  state.ex = +b.dataset.ex;
  renderConsole();
  if (state.sent) send(true);
}));
$("send").addEventListener("click", () => send());
$("reset").addEventListener("click", () => {
  blacked().clear();
  renderConsole();
  if (state.sent) update();
});
$("own-text").addEventListener("input", (e) => { state.own = e.target.value.trim(); });
$("own-text").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
});

// A button reached with Tab keeps Enter for itself; after a mouse click Enter sends.
let tabbed = false;
document.addEventListener("pointerdown", () => { tabbed = false; });
document.addEventListener("keydown", (e) => {
  if (e.key === "Tab") tabbed = true;
  if (e.target.closest("textarea")) return;
  if (e.key === "Enter") {
    if (tabbed && e.target.closest("button")) return;
    e.preventDefault();
    send();
  } else if (e.key === "1") setMode("kq");
  else if (e.key === "2") setMode("tg");
  else if (e.key === "3" && extractor) setMode("own");
});

/* ---------------- start ---------------- */

$("zone-crowd").textContent = `${crowd.length} of the ${N} patients the remote side could already have records of`;
$("patient-who").textContent = CASE.card.who;
$("patient-tags").replaceChildren(...CASE.card.tags.map((t) => { const li = document.createElement("li"); li.textContent = t; return li; }));

renderConsole();
requestAnimationFrame(frame);
loadAttacker();

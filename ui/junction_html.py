"""Animated two-junction view (fixed vs adaptive) rendered as a Streamlit HTML component.

Python precomputes the whole run; the browser replays it with smooth vehicle motion.
"""
import json

TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}
body{margin:0;background:#0e1117;color:#e6edf3;font-family:"Source Sans 3","Segoe UI",system-ui,sans-serif;padding:4px}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px}
button{background:#1c2430;color:#e6edf3;border:1px solid #30363d;border-radius:8px;padding:7px 14px;font-size:14px;cursor:pointer}
button:hover{border-color:#58a6ff}
button.on{background:#1f6feb;border-color:#1f6feb}
input[type=range]{width:160px;accent-color:#1f6feb}
.clock{margin-left:auto;font-variant-numeric:tabular-nums;font-size:20px;font-weight:600}
.kpis{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-bottom:10px}
.kpi{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:8px 10px}
.kpi .l{font-size:12px;color:#8b949e}
.kpi .v{font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}
.kpi .v.a{color:#58a6ff}.kpi .v.g{color:#3fb950}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.panel{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:10px;min-width:0}
.ph{display:flex;align-items:center;gap:8px;font-weight:600;margin-bottom:6px;flex-wrap:wrap}
.tag{background:#1f6f43;color:#fff;border-radius:6px;padding:2px 8px;font-size:12px}
.tag.c{background:#8a6d1f}
canvas{width:100%;height:auto;display:block;border-radius:8px}
@media(max-width:760px){.grid{grid-template-columns:1fr}.kpis{grid-template-columns:repeat(2,1fr)}.clock{margin-left:0}}
</style></head>
<body>
<div class="bar">
  <button id="run">Run</button><button id="pause">Pause</button><button id="reset">Reset</button><button id="skip">Skip to end</button>
  <label>Speed <input id="spd" type="range" min="1" max="16" step="1" value="4"></label>
  <span class="clock" id="clock">08:00:00</span>
</div>
<div class="kpis">
  <div class="kpi"><div class="l">Avg delay, fixed (s/veh)</div><div class="v" id="kF">0.0</div></div>
  <div class="kpi"><div class="l">Avg delay, adaptive (s/veh)</div><div class="v a" id="kA">0.0</div></div>
  <div class="kpi"><div class="l">Delay reduction</div><div class="v g" id="kG">0%</div></div>
  <div class="kpi"><div class="l">Waiting now (fixed / adaptive)</div><div class="v" id="kW">0 / 0</div></div>
  <div class="kpi"><div class="l">Phase changes (fixed / adaptive)</div><div class="v" id="kS">0 / 0</div></div>
</div>
<div class="grid">
  <div class="panel"><div class="ph">Fixed-time <span class="tag" id="tF">Ready</span></div><canvas id="cF"></canvas></div>
  <div class="panel"><div class="ph">Adaptive PRML <span class="tag" id="tA">Ready</span></div><canvas id="cA"></canvas></div>
</div>
<script>
const D = __DATA__;
const T = D.T, S = 520, C = 260, RW = 52, LO = 22;
const LANES = ["N", "S", "E", "W"];
const AX = {N: 0, S: 0, E: 1, W: 1};
const AXN = ["North-South green", "East-West green"];
const PAL = ["#e0584f", "#f2b84b", "#58b4d8", "#ececec", "#9b87d6", "#7fbf7f", "#d7a86e", "#6fa8dc"];
const POS = {
  N: d => [C - LO, C - RW - d, Math.PI / 2],
  S: d => [C + LO, C + RW + d, -Math.PI / 2],
  E: d => [C + RW + d, C - LO, Math.PI],
  W: d => [C - RW - d, C + LO, 0]
};
const LAMP = {N: [C - RW - 16, C - RW - 16], E: [C + RW + 16, C - RW - 16], S: [C + RW + 16, C + RW + 16], W: [C - RW - 16, C + RW + 16]};
const LBL = {N: [C + RW + 14, 38, "left"], S: [C - RW - 14, S - 22, "right"], E: [S - 26, C + RW + 26, "right"], W: [26, C - RW - 18, "left"]};

let rate = 4, simT = 0, appl = 0, running = false, last = performance.now();
const $ = id => document.getElementById(id);

const ctls = ["fixed", "adaptive"].map(key => {
  const cv = $(key === "fixed" ? "cF" : "cA");
  const dpr = window.devicePixelRatio || 1;
  cv.width = S * dpr; cv.height = S * dpr;
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return {data: D[key], ctx, cars: {N: [], S: [], E: [], W: []}, pass: [], tag: $(key === "fixed" ? "tF" : "tA")};
});

function newCar(l, d) {
  const truck = Math.random() < 0.2;
  return {l, d, tgt: 0, dep: false, L: truck ? 50 : 34, W: truck ? 20 : 18,
          col: PAL[Math.floor(Math.random() * PAL.length)]};
}

function retarget(ctl) {
  for (const l of LANES) {
    const q = ctl.cars[l];
    let d = 0;
    q.forEach((c, i) => { d = i === 0 ? c.L / 2 + 6 : d + q[i - 1].L / 2 + c.L / 2 + 8; c.tgt = d; });
  }
}

function snap(ctl, sec) {
  ctl.cars = {N: [], S: [], E: [], W: []};
  ctl.pass = [];
  if (sec > 0) LANES.forEach((l, i) => {
    for (let k = 0; k < ctl.data.q[i][sec - 1]; k++) ctl.cars[l].push(newCar(l, 0));
  });
  retarget(ctl);
  for (const l of LANES) ctl.cars[l].forEach(c => c.d = c.tgt);
}

function applySec(ctl, sec) {
  LANES.forEach((l, i) => {
    const q = ctl.cars[l];
    for (let k = 0; k < D.arr[i][sec]; k++) q.push(newCar(l, 300));
    for (let k = ctl.data.srv[i][sec]; k > 0 && q.length; k--) {
      const c = q.shift();
      c.dep = true;
      c.l = l;
      ctl.pass.push(c);
    }
  });
  retarget(ctl);
}

function animate(ctl) {
  for (const l of LANES) for (const c of ctl.cars[l]) c.d += (c.tgt - c.d) * 0.08;
  if (running) {
    const v = Math.min(10, 0.8 + rate * 0.6);
    for (const c of ctl.pass) c.d -= v;
  }
  ctl.pass = ctl.pass.filter(c => c.d > -360);
}

function rr(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawCar(ctx, c, braking) {
  const [x, y, a] = POS[c.l](c.d);
  const hl = c.L / 2, hw = c.W / 2;
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(a);
  ctx.shadowColor = "rgba(0,0,0,.55)"; ctx.shadowBlur = 6; ctx.shadowOffsetY = 3;
  rr(ctx, -hl, -hw, c.L, c.W, 5);
  ctx.fillStyle = c.col; ctx.fill();
  ctx.shadowColor = "transparent"; ctx.shadowBlur = 0; ctx.shadowOffsetY = 0;
  rr(ctx, hl * 0.15, -hw + 3, hl * 0.55, c.W - 6, 3);
  ctx.fillStyle = "rgba(15,25,35,.6)"; ctx.fill();
  ctx.fillStyle = "#fff7c7";
  ctx.beginPath(); ctx.arc(hl - 3, -hw + 4, 2.2, 0, 7); ctx.arc(hl - 3, hw - 4, 2.2, 0, 7); ctx.fill();
  ctx.fillStyle = braking ? "#ff3b30" : "#6b1d1a";
  if (braking) { ctx.shadowColor = "#ff3b30"; ctx.shadowBlur = 10; }
  ctx.beginPath(); ctx.arc(-hl + 3, -hw + 4, 2.2, 0, 7); ctx.arc(-hl + 3, hw - 4, 2.2, 0, 7); ctx.fill();
  ctx.restore();
}

function draw(ctl) {
  const ctx = ctl.ctx, has = appl > 0, idx = Math.max(0, appl - 1);
  ctx.clearRect(0, 0, S, S);
  ctx.fillStyle = "#1b2129"; ctx.fillRect(0, 0, S, S);
  ctx.fillStyle = "#2a313b";
  ctx.fillRect(0, C - RW, S, 2 * RW);
  ctx.fillRect(C - RW, 0, 2 * RW, S);
  ctx.fillStyle = "#353d49";
  ctx.fillRect(C - RW, C - RW, 2 * RW, 2 * RW);

  ctx.strokeStyle = "rgba(230,237,243,.4)"; ctx.lineWidth = 2; ctx.setLineDash([12, 12]);
  ctx.beginPath();
  ctx.moveTo(C, 0); ctx.lineTo(C, C - RW); ctx.moveTo(C, C + RW); ctx.lineTo(C, S);
  ctx.moveTo(0, C); ctx.lineTo(C - RW, C); ctx.moveTo(C + RW, C); ctx.lineTo(S, C);
  ctx.stroke(); ctx.setLineDash([]);

  ctx.strokeStyle = "#f5f5f5"; ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(C - RW, C - RW); ctx.lineTo(C, C - RW);
  ctx.moveTo(C, C + RW); ctx.lineTo(C + RW, C + RW);
  ctx.moveTo(C + RW, C - RW); ctx.lineTo(C + RW, C);
  ctx.moveTo(C - RW, C); ctx.lineTo(C - RW, C + RW);
  ctx.stroke();

  for (const l of LANES) for (const c of ctl.cars[l]) drawCar(ctx, c, true);
  for (const c of ctl.pass) drawCar(ctx, c, false);

  const ax = has ? ctl.data.ax[idx] : -1;
  const green = has && ctl.data.st[idx] === 1;
  for (const l of LANES) {
    const [x, y] = LAMP[l];
    let col = "#c8453b";
    if (has && AX[l] === ax) col = green ? "#3fb950" : "#e3a21a";
    ctx.beginPath(); ctx.arc(x, y, 9, 0, 7);
    ctx.fillStyle = col; ctx.shadowColor = col; ctx.shadowBlur = 14; ctx.fill();
    ctx.shadowBlur = 0; ctx.strokeStyle = "#0b0f14"; ctx.lineWidth = 2; ctx.stroke();
  }

  ctx.font = "600 14px 'Source Sans 3', system-ui, sans-serif";
  ctx.fillStyle = "#e6edf3";
  for (const l of LANES) {
    const [x, y, al] = LBL[l];
    ctx.textAlign = al; ctx.textBaseline = "alphabetic";
    ctx.fillText(`${l} ${has ? ctl.data.q[LANES.indexOf(l)][idx] : 0}`, x, y);
  }

  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.font = "600 15px 'Source Sans 3', system-ui, sans-serif";
  ctx.fillStyle = "#ffffff";
  let center = "ready", tag = "Ready", tagCls = "tag";
  if (has && green) { center = `${ctl.data.gel[idx]} s green`; tag = AXN[ax]; }
  else if (has) { center = `${ctl.data.rem[idx]} s clearing`; tag = "Clearing"; tagCls = "tag c"; }
  ctx.fillText(center, C, C);
  ctl.tag.textContent = tag;
  ctl.tag.className = tagCls;
}

function kpis() {
  const has = appl > 0, idx = Math.max(0, appl - 1);
  const F = ctls[0].data, A = ctls[1].data;
  const avgF = has ? F.cumd[idx] / Math.max(1, F.cuma[idx]) : 0;
  const avgA = has ? A.cumd[idx] / Math.max(1, A.cuma[idx]) : 0;
  const gain = avgF > 0 ? (avgF - avgA) / avgF * 100 : 0;
  const wF = has ? LANES.reduce((s, _, i) => s + F.q[i][idx], 0) : 0;
  const wA = has ? LANES.reduce((s, _, i) => s + A.q[i][idx], 0) : 0;
  $("kF").textContent = avgF.toFixed(1);
  $("kA").textContent = avgA.toFixed(1);
  $("kG").textContent = `${gain >= 0 ? "+" : ""}${gain.toFixed(1)}%`;
  $("kW").textContent = `${wF} / ${wA}`;
  $("kS").textContent = has ? `${F.sw[idx]} / ${A.sw[idx]}` : "0 / 0";
  const s = 28800 + Math.floor(simT), p = n => String(n).padStart(2, "0");
  $("clock").textContent = `${p(Math.floor(s / 3600))}:${p(Math.floor(s % 3600 / 60))}:${p(s % 60)}`;
}

function setUI() {
  $("run").classList.toggle("on", running);
  $("pause").classList.toggle("on", !running && appl > 0 && appl < T);
}

function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (running) {
    simT = Math.min(T, simT + dt * rate);
    const target = Math.floor(simT);
    while (appl < target) { ctls.forEach(c => applySec(c, appl)); appl++; }
    if (simT >= T) { running = false; setUI(); }
  }
  ctls.forEach(c => { animate(c); draw(c); });
  kpis();
  requestAnimationFrame(frame);
}

$("run").onclick = () => {
  if (simT >= T) { simT = 0; appl = 0; ctls.forEach(c => snap(c, 0)); }
  running = true; last = performance.now(); setUI();
};
$("pause").onclick = () => { running = false; setUI(); };
$("reset").onclick = () => { running = false; simT = 0; appl = 0; ctls.forEach(c => snap(c, 0)); setUI(); };
$("skip").onclick = () => { running = false; simT = T; appl = T; ctls.forEach(c => snap(c, T)); setUI(); };
$("spd").oninput = e => { rate = +e.target.value; };

ctls.forEach(c => snap(c, 0));
setUI();
requestAnimationFrame(frame);
</script></body></html>
"""


def build_html(payload):
    """Embed the precomputed run into the HTML template."""
    return TEMPLATE.replace("__DATA__", json.dumps(payload))

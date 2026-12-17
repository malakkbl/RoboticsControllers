"use strict";
const $ = id => document.getElementById(id);
let spec = null, path = [], trace = [], robotRow = null, drawing = false, drawn = [[0, 0]];
let runState = "idle", working = false, anim = null, mode = "";

async function api(url, body, method) {
  const opts = body === undefined && method !== "POST" ? {} :
    { method: "POST", headers: { "Content-Type": "application/json", "X-Dashboard": "1" }, body: JSON.stringify(body || {}) };
  let res;
  try { res = await fetch(url, opts); } catch { throw new Error("The dashboard server does not answer. Is Docker still running?"); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "request failed (" + res.status + ")");
  return data;
}

function show(page) {
  for (const p of ["connect", "choose", "pid"]) $("page-" + p).hidden = p !== page;
  if (page === "pid") { loadPaths(); resize(); }
}
function banner(text, error) { $("banner").textContent = text; $("banner").classList.toggle("error", !!error); }
function addLog(text) { const l = $("log"); l.textContent += text + "\n"; l.textContent = l.textContent.slice(-6000); l.scrollTop = l.scrollHeight; }
const guard = fn => async (...a) => { try { await fn(...a); } catch (e) { banner(e.message, true); addLog(e.message); } };

// ---- connect and navigation -----------------------------------------------------------
$("host").value = localStorage.getItem("host") || "";
$("user").value = localStorage.getItem("user") || "";
$("login").onsubmit = async e => {
  e.preventDefault();
  $("login-msg").textContent = "Connecting and copying your code...";
  try {
    await api("/api/connect", { host: $("host").value, user: $("user").value, password: $("password").value });
    localStorage.setItem("host", $("host").value); localStorage.setItem("user", $("user").value);
    $("password").value = ""; $("login-msg").textContent = "";
    await refresh(); show("choose");
  } catch (err) { $("login-msg").textContent = err.message; }
};
$("choose-pid").onclick = () => show("pid");
$("back").onclick = () => show("choose");
for (const b of document.querySelectorAll(".disconnect"))
  b.onclick = guard(async () => { await api("/api/disconnect", {}, "POST"); show("connect"); });

// ---- status ---------------------------------------------------------------------------
async function refresh() {
  const s = await api("/api/state");
  for (const n of ["desktop", "hardware", "pid"]) $("l-" + n).classList.toggle("on", s[n]);
  for (const el of document.querySelectorAll(".who")) el.textContent = s.who;
  runState = s.run; buttons();
  return s;
}
function buttons() {
  const idle = runState === "idle";
  $("run").disabled = !spec || !idle || working || drawing;
  $("preview").disabled = !spec || !idle || drawing;
  for (const b of document.querySelectorAll("[data-robot]")) b.disabled = !idle || working;
}
setInterval(async () => {
  if (working || !$("page-connect").hidden) return;
  try { if (!(await refresh()).connected) { show("connect"); $("login-msg").textContent = "The connection to the Pi was lost."; } } catch {}
}, 3000);

for (const b of document.querySelectorAll("[data-robot]")) b.onclick = guard(async () => {
  working = true; buttons(); banner("Working on the robot, this takes up to half a minute...");
  try { await api("/api/robot/" + b.dataset.robot, {}, "POST"); banner("Done."); }
  finally { working = false; await refresh(); }
});
for (const b of document.querySelectorAll("[data-log]")) b.onclick = guard(async () =>
  addLog("----- " + b.dataset.log + " -----\n" + (await api("/api/log/" + b.dataset.log)).text));

// ---- paths ------------------------------------------------------------------------------
async function loadPaths(data) {
  data = data || await api("/api/paths");
  for (const [box, type, names] of [["presets", "preset", data.presets], ["files", "file", data.files]]) {
    $(box).replaceChildren(...names.map(name => {
      const b = document.createElement("button");
      b.textContent = name; b.dataset.key = type + ":" + name;
      b.onclick = guard(() => select({ type, name }));
      return b;
    }));
  }
  const s = data.settings;
  $("settings").textContent = `speed ${s.speed} m/s · kp ${s.kp} · kd ${s.kd} · lookahead ${s.lookahead} m (from config.yaml)`;
  mark();
}
function mark() {
  for (const b of document.querySelectorAll(".list button"))
    b.classList.toggle("on", !!spec && b.dataset.key === spec.type + ":" + spec.name);
}
async function select(next) {
  if (runState !== "idle") throw new Error("A run is going on. Press STOP first.");
  setDrawing(false);
  const d = await api("/api/path", next);
  spec = next; path = d.points; reset(); mark();
  const r = d.room;
  $("path-info").textContent = `${d.length} m. Free floor needed: ${r.ahead} m ahead, ${r.left} m left, ${r.right} m right, ${r.behind} m behind, plus a margin.`;
  banner((next.name || "Your drawing") + " selected. Preview it, or run it on the robot."); buttons(); draw();
}
function reset() { cancelAnimationFrame(anim); trace = []; robotRow = null; mode = ""; $("telemetry").textContent = ""; }

$("upload").onchange = guard(async e => {
  const file = e.target.files[0]; if (!file) return;
  const name = file.name.replace(/\.[^.]*$/, "").replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 40);
  e.target.value = "";
  await loadPaths(await api("/api/paths", { name, text: await file.text() }));
  await select({ type: "file", name });
});

function setDrawing(on) {
  drawing = on; $("draw").classList.toggle("on", on); $("draw-tools").hidden = !on; buttons(); draw();
}
$("draw").onclick = () => {
  if (runState !== "idle") return;
  if (drawing) { setDrawing(false); return; }
  reset(); spec = null; path = []; drawn = [[0, 0]]; mark(); setDrawing(true);
  $("path-info").textContent = ""; banner("Click to add points, then Save.");
};
$("undo").onclick = () => { if (drawn.length > 1) drawn.pop(); draw(); };
$("clear").onclick = () => { drawn = [[0, 0]]; draw(); };
$("save").onclick = guard(async () => {
  const name = $("draw-name").value.trim();
  await loadPaths(await api("/api/paths", { name, points: drawn }));
  $("draw-name").value = "";
  await select({ type: "file", name });
});

// ---- run, preview, stop ------------------------------------------------------------------
$("preview").onclick = guard(async () => {
  reset(); banner("Simulating...");
  const d = await api("/api/preview", spec);
  mode = "preview";
  banner(`SIMULATION (not the robot): ${d.reached ? "reaches the end" : "does NOT reach the end"} in ${d.duration} s, ${d.rmse_cm} cm RMS from the path. Shown 4x faster.`);
  const t0 = performance.now(); let i = 0;
  const step = now => {
    const t = 4 * (now - t0) / 1000;
    while (i < d.rows.length && d.rows[i][0] <= t) addRow(d.rows[i++]);
    draw();
    if (i < d.rows.length) anim = requestAnimationFrame(step);
  };
  anim = requestAnimationFrame(step);
});
$("run").onclick = guard(async () => {
  const where = $("path-info").textContent;
  if (!confirm("The robot will start moving.\n\n" + where + "\n\nIs the floor clear and are you next to the robot?")) return;
  reset(); mode = "live"; banner("Reading the robot's position...");
  await api("/api/run", spec); runState = "preparing"; buttons();
});
const stop = guard(async () => { banner("Stopping..."); await api("/api/stop", {}, "POST"); banner("Stopped."); });
$("stop").onclick = stop;
document.addEventListener("keydown", e => {
  if ($("page-pid").hidden || e.target.tagName === "INPUT") return;
  if (e.key === "Escape" || e.code === "Space") { e.preventDefault(); stop(); }
});

function addRow(row) {
  robotRow = row; trace.push([row[1], row[2]]);
  const [t, x, y, , v, w, , , cte] = row;
  $("telemetry").textContent = `${mode === "preview" ? "simulated" : "robot"}: t ${t.toFixed(1)} s · ahead ${x.toFixed(2)} m · left ${y.toFixed(2)} m · v ${v.toFixed(2)} m/s · turn ${w.toFixed(2)} rad/s · off path ${(100 * cte).toFixed(1)} cm`;
}

const events = new EventSource("/api/events");
events.onmessage = m => {
  const e = JSON.parse(m.data);
  if (e.kind === "log") addLog(e.text);
  if (e.kind === "error") banner(e.text, true);
  if (e.kind === "start") { reset(); mode = "live"; path = e.path; banner("RUNNING on the robot. Positions are what the robot believes (odometry)."); draw(); }
  if (e.kind === "pose" && mode === "live") { addRow(e.row); draw(); }
  if (e.kind === "run") {
    const was = runState; runState = e.state; buttons();
    if (was === "running" && e.state === "idle" && !$("banner").classList.contains("error")) banner("Run finished.");
  }
};

// ---- the big screen: the robot's start is the origin, ahead = up, left = left ----------
const canvas = $("screen"), ctx = canvas.getContext("2d");
let view = { s: 100, cx: 0, cy: 0 };
const toScreen = ([x, y]) => [canvas.clientWidth / 2 - (y - view.cy) * view.s, canvas.clientHeight / 2 - (x - view.cx) * view.s];
function fit() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (drawing) { view = { s: Math.min(w, h) / 4.4, cx: 0, cy: 0 }; return; }
  const pts = [[0, 0], [0.5, 0.5], [-0.5, -0.5], ...path, ...trace];
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const dx = Math.max(...xs) - Math.min(...xs), dy = Math.max(...ys) - Math.min(...ys);
  view = { s: Math.min(w / (dy + 0.8), h / (dx + 0.8)), cx: (Math.max(...xs) + Math.min(...xs)) / 2, cy: (Math.max(...ys) + Math.min(...ys)) / 2 };
}
function line(pts, color, width, dash) {
  if (pts.length < 2) return;
  ctx.beginPath(); pts.forEach((p, i) => ctx[i ? "lineTo" : "moveTo"](...toScreen(p)));
  ctx.strokeStyle = color; ctx.lineJoin = "round"; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]);
}
function dot(p, color, r) { ctx.beginPath(); ctx.arc(...toScreen(p), r, 0, 7); ctx.fillStyle = color; ctx.fill(); }
function draw() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w) return;
  fit(); ctx.clearRect(0, 0, w, h);
  const spanX = h / view.s / 2 + 1, spanY = w / view.s / 2 + 1;
  ctx.fillStyle = "#8a93a0"; ctx.font = "11px system-ui";
  for (let x = Math.floor((view.cx - spanX) * 2) / 2; x <= view.cx + spanX; x += 0.5) {
    line([[x, view.cy - spanY], [x, view.cy + spanY]], x === 0 ? "#b9c0ca" : "#e1e4e9", 1);
    ctx.fillText(x + " m", 4, toScreen([x, 0])[1] - 3);
  }
  for (let y = Math.floor((view.cy - spanY) * 2) / 2; y <= view.cy + spanY; y += 0.5)
    line([[view.cx - spanX, y], [view.cx + spanX, y]], y === 0 ? "#b9c0ca" : "#e1e4e9", 1);
  const shown = drawing ? drawn : path;
  line(shown, "#444c56", 2, [7, 5]);
  if (drawing) drawn.forEach(p => dot(p, "#444c56", 4));
  else if (path.length) dot(path[path.length - 1], "#d1242f", 6);
  dot([0, 0], "#1a9b50", 6);
  line(trace, "#1f6feb", 3);
  if (robotRow && Number.isFinite(robotRow[6])) dot([robotRow[6], robotRow[7]], "#e8821e", 5);
  const [x, y, th] = robotRow ? [robotRow[1], robotRow[2], robotRow[3]] : [0, 0, 0];
  const at = (f, s) => [x + f * Math.cos(th) - s * Math.sin(th), y + f * Math.sin(th) + s * Math.cos(th)];
  ctx.beginPath();                                   // the robot, roughly to scale (about 20 cm)
  [at(0.12, 0), at(-0.08, 0.09), at(-0.05, 0), at(-0.08, -0.09)].forEach((p, i) => ctx[i ? "lineTo" : "moveTo"](...toScreen(p)));
  ctx.closePath(); ctx.fillStyle = "rgba(209,36,47,.85)"; ctx.fill();
}
canvas.onclick = e => {
  if (!drawing) return;
  const r = canvas.getBoundingClientRect();
  const x = view.cx - (e.clientY - r.top - canvas.clientHeight / 2) / view.s;
  const y = view.cy - (e.clientX - r.left - canvas.clientWidth / 2) / view.s;
  drawn.push([+x.toFixed(3), +y.toFixed(3)]); draw();
};
function resize() {
  const d = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * d; canvas.height = canvas.clientHeight * d;
  ctx.setTransform(d, 0, 0, d, 0, 0); draw();
}
window.onresize = resize;

refresh().then(s => { if (s.connected) show("choose"); }).catch(() => {});

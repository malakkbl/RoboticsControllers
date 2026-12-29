"use strict";
// Adds the choice of controller and speed to the normal dashboard page (dashboard/static). Uses its api(), guard(), banner().
(() => {
  const box = document.createElement("div");
  box.innerHTML = `
    <h2>Controller (study)</h2>
    <label>Controller <select id="study-controller" style="display:block;width:100%;padding:8px;font:inherit"></select></label>
    <label>Top speed <select id="study-speed" style="display:block;width:100%;padding:8px;font:inherit"></select></label>
    <p class="hint" id="study-details"></p>
    <button id="study-results" style="width:100%">Results so far</button>`;
  const runTitle = [...document.querySelectorAll("#page-pid aside h2")].find(h => h.textContent === "Run");
  runTitle.before(box);
  $("settings").hidden = true;                       // it shows the gains of config.yaml, which may not be the ones used
  const controller = $("study-controller"), speed = $("study-speed");

  function fill(d) {
    if (!controller.options.length) {
      for (const [k, name] of Object.entries(d.controllers)) controller.add(new Option(name, k));
      for (const v of d.speeds) speed.add(new Option(v.toFixed(2) + " m/s", v));
    }
    controller.value = d.controller; speed.value = d.speed; $("study-details").textContent = d.details;
  }
  const change = guard(async () => {
    try {
      fill(await api("/api/study", { controller: controller.value, speed: +speed.value }));
      banner(controller.selectedOptions[0].text + " at " + speed.selectedOptions[0].text + ". Preview it before the first run.");
    } catch (e) { fill(await api("/api/study")); throw e; }   // refused: show what is really set
  });
  controller.onchange = speed.onchange = change;
  setInterval(() => { controller.disabled = speed.disabled = runState !== "idle"; }, 300);

  $("study-results").onclick = guard(async () => {
    const rows = (await api("/api/study/results")).rows;
    addLog("----- results (as the robot believes) -----");
    if (!rows.length) addLog("none yet");
    for (const r of rows)
      addLog(`${r.path} | ${r.controller} ${r.v_ref.toFixed(2)} m/s | rms ${r.rms_cm.toFixed(1)} cm, max ${r.max_cm.toFixed(1)} cm, ${r.time_s.toFixed(0)} s${r.reached ? "" : " | DID NOT FINISH"}`);
  });
  api("/api/study").then(fill).catch(e => banner(e.message, true));
})();

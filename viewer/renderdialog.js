// The "Render video" dialog: size, keyframes taken from the live view, timing, preview and rendering.
import { viewOf, applyView, sameView, makePath } from "./campath.js";
import { recordVideo, pickConfig, bitrate } from "./recvideo.js";

const LOCK = "1080x2340", FPS = 30;
const SIZES = [
  ["Widescreen", [["1920x1080", "Full HD"], ["2560x1440", "QHD"], ["3840x2160", "4K"], ["2560x1080", "Ultrawide"]]],
  ["Portrait", [[LOCK, "Phone lock screen"], ["1080x1920", "Vertical video"], ["1080x1350", "Portrait post"]]],
];
const MOVE = 12, HOLD = 2, NEW_GAP = 4;           // seconds: the preset move, its hold, and an added keyframe once timings are edited
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const tidy = (s) => Math.round(s * 10) / 10;

// app: { renderer, camera, controls, sceneName(), presets(): [start, end], fov(): the video's vertical field of view,
//   layout(): fit the live view, drawFull(): draw one full-quality frame, showFrame(on), stopOrbit(), stopLoop(), startLoop(), perf, custom? }
export function createRenderDialog(app) {
  const { renderer, camera, controls } = app, canvas = renderer.domElement, dlg = $("renderDlg"), plans = {};
  const fps = app.custom && app.custom.fps || FPS;
  let open = false, plan = null, preview = null, job = null, blob = null, blobName = "", W = 1080, H = 2340, canEncode = null, opener = null;

  // ---- size ----
  const sel = $("rvSize");
  if (app.custom && app.custom.W && app.custom.H) sel.append(el("option", { value: app.custom.W + "x" + app.custom.H, textContent: `Custom, ${app.custom.W} × ${app.custom.H}` }));
  for (const [group, list] of SIZES) sel.append(el("optgroup", { label: group }, ...list.map(([v, name]) => el("option", { value: v, textContent: name + ", " + v.replace("x", " × ") }))));
  const custom = !!(app.custom && app.custom.W && app.custom.H);
  if (!custom) sel.value = LOCK;
  const readSize = () => { [W, H] = sel.value.split("x").map(Number); };
  readSize();
  sel.addEventListener("change", () => { readSize(); stopPreview(); app.layout(); staleThumbs(); refresh(); });
  async function checkSizes() {                    // grey out what this browser can't encode
    if (canEncode !== null) return;
    const opts = [...sel.options], max = renderer.capabilities.maxTextureSize;
    const ok = await Promise.all(opts.map(async (o) => { const [w, h] = o.value.split("x").map(Number); return Math.max(w, h) <= max && !!await pickConfig(w, h, fps); }));
    opts.forEach((o, i) => { if (!ok[i]) { o.disabled = true; o.textContent += " (not supported here)"; } });
    canEncode = ok.some(Boolean);
    if (canEncode && sel.selectedOptions[0].disabled) { sel.value = opts[ok.indexOf(true)].value; sel.dispatchEvent(new Event("change")); }
    refresh();
  }

  // ---- where the live view and the outline go ----
  function stage() {
    const r = dlg.getBoundingClientRect(), side = r.height >= innerHeight - 1;
    return { w: Math.max(50, side ? innerWidth - r.width : innerWidth), h: Math.max(50, side ? innerHeight : innerHeight - r.height) };
  }
  function outline(s) {
    const m = s.w < 600 ? 10 : 24, h = Math.min(s.h - 2 * m, (s.w - 2 * m) * H / W), w = h * W / H;
    return { x: (s.w - w) / 2, y: (s.h - h) / 2, w, h };
  }
  // the live lens is widened so that the outline holds exactly the video's own field of view
  function view() {
    const s = stage(), o = outline(s), box = $("rvStage").style, f = $("rvFrame").style;
    box.width = s.w + "px"; box.height = s.h + "px";
    f.left = o.x + "px"; f.top = o.y + "px"; f.width = o.w + "px"; f.height = o.h + "px";
    $("rvFrameSize").textContent = W + " × " + H; $("rvFrameSize").hidden = o.w < 150;
    $("rvHint").hidden = !(o.x > 240 || o.y > 60);
    return { w: s.w, h: s.h, fov: 2 * Math.atan(Math.tan(app.fov() * Math.PI / 360) * s.h / o.h) * 180 / Math.PI, outline: o };
  }

  // ---- keyframes ----
  const key = (v, tag = "") => ({ v, tag, thumb: el("canvas"), stale: true });
  function newPlan() {
    const [a, b] = app.presets(), v = (p) => ({ ...p, t: [0, 0, 0] });
    return { keys: [key(v(a), "Side view"), key(v(b), "Head-on view")], gaps: [MOVE], hold: HOLD, timed: false };
  }
  const now = () => viewOf(camera, controls.target);
  const moveSecs = () => plan.gaps.reduce((a, b) => a + b, 0), total = () => moveSecs() + plan.hold;
  const spread = () => { const n = plan.keys.length - 1; plan.gaps = new Array(n).fill(tidy(MOVE / n)); };
  const name = (i) => i === 0 ? "Start" : i === plan.keys.length - 1 ? "End" : "Keyframe " + (i + 1);
  function addKey() {
    stopPreview();
    plan.keys.splice(-1, 0, key(now()));
    if (plan.timed) plan.gaps.push(NEW_GAP); else spread();       // until a timing is edited the total stays the same
    draw(); $("rvAdd").scrollIntoView({ block: "nearest" });
  }
  function dropKey(i) {
    stopPreview();
    plan.keys.splice(i, 1);
    if (plan.timed) plan.gaps.splice(i - 1, 2, tidy(Math.min(60, plan.gaps[i - 1] + plan.gaps[i]))); else spread();
    draw();
  }
  // Reordering moves the views; the timings stay where they are, and whatever lands first or last is the start or end
  function moveKey(from, to) {
    stopPreview();
    if (from !== to) plan.keys.splice(to, 0, ...plan.keys.splice(from, 1));
    draw();
  }
  // Drag a card by any free part of it with a mouse, or by its grip on a touch screen, where the rest of the list scrolls
  let drag = null;
  const list = $("rvKeys"), body = $("rvBody");
  list.addEventListener("pointerdown", (e) => {
    const row = e.target.closest(".key"), grip = e.target.closest(".grip");
    if (drag || !row || e.button !== 0 || !grip && (e.pointerType === "touch" || e.target.closest("button"))) return;
    const from = plan.keys.findIndex((k) => k.row === row);
    e.preventDefault(); if (document.activeElement) document.activeElement.blur();     // a half-typed timing is taken first, which redraws the list
    stopPreview(); list.setPointerCapture(e.pointerId);
    drag = { id: e.pointerId, from, to: from, y0: e.clientY, y: e.clientY, scroll0: body.scrollTop, tops: plan.keys.map((k) => k.row.offsetTop) };
    list.classList.add("dragging"); plan.keys[from].row.classList.add("held"); drag.raf = requestAnimationFrame(dragFrame);
  });
  function dragFrame() {
    const d = drag, b = body.getBoundingClientRect(), edge = 40;
    const push = d.y < b.top + edge ? d.y - b.top - edge : d.y > b.bottom - edge ? d.y - b.bottom + edge : 0;
    if (push && Math.abs(d.y - d.y0) > 4) body.scrollTop += Math.max(-10, Math.min(10, push / 4));       // scroll when held near an edge
    const n = plan.keys.length, at = Math.max(d.tops[0], Math.min(d.tops[n - 1], d.tops[d.from] + d.y - d.y0 + body.scrollTop - d.scroll0));
    d.to = d.tops.reduce((best, t, i) => Math.abs(t - at) < Math.abs(d.tops[best] - at) ? i : best, 0);
    plan.keys.forEach((k, i) => {
      const slot = i === d.from ? d.to : i > d.from && i <= d.to ? i - 1 : i < d.from && i >= d.to ? i + 1 : i;
      k.row.style.transform = `translateY(${(i === d.from ? at : d.tops[slot]) - d.tops[i]}px)`; k.nameEl.textContent = name(slot);
    });
    d.raf = requestAnimationFrame(dragFrame);
  }
  function endDrag(keep) {
    if (!drag) return;
    const d = drag; drag = null; cancelAnimationFrame(d.raf); list.classList.remove("dragging");
    if (list.hasPointerCapture(d.id)) list.releasePointerCapture(d.id);
    moveKey(d.from, keep ? d.to : d.from);
  }
  list.addEventListener("pointermove", (e) => { if (drag && e.pointerId === drag.id) drag.y = e.clientY; });
  list.addEventListener("pointerup", (e) => { if (drag && e.pointerId === drag.id) { drag.y = e.clientY; cancelAnimationFrame(drag.raf); dragFrame(); endDrag(true); } });
  list.addEventListener("pointercancel", (e) => { if (drag && e.pointerId === drag.id) endDrag(false); });

  function secsInput(value, min, label, set) {
    const inp = el("input", { type: "number", min, max: 60, step: 0.1, value: value.toFixed(1), inputMode: "decimal" });
    inp.setAttribute("aria-label", label);
    inp.addEventListener("change", () => { const v = parseFloat(inp.value); if (Number.isFinite(v)) { set(tidy(Math.max(min, Math.min(60, v)))); stopPreview(); } draw(); });
    return inp;
  }
  function draw() {                                // the list, rebuilt after each change
    list.textContent = "";
    plan.keys.forEach((k, i) => {
      const last = i === plan.keys.length - 1;
      const set = el("button", { type: "button", textContent: "Set to current view" }), go = el("button", { type: "button", textContent: "Go to" });
      set.addEventListener("click", () => { stopPreview(); k.v = now(); k.tag = ""; k.stale = true; refresh(); });
      go.addEventListener("click", () => { stopPreview(); settle(); applyView(k.v, camera, controls.target); refresh(); });
      const acts = el("div", { className: "acts" }, set, go);
      if (i > 0 && !last) { const x = el("button", { type: "button", textContent: "✕", className: "x", title: "Delete" }); x.setAttribute("aria-label", "Delete " + name(i).toLowerCase()); x.addEventListener("click", () => dropKey(i)); acts.append(x); }
      set.setAttribute("aria-label", "Set " + name(i).toLowerCase() + " to current view"); go.setAttribute("aria-label", "Go to " + name(i).toLowerCase());
      k.nameEl = el("span", { textContent: name(i) }); k.tagEl = el("span", { className: "tag" });
      const grip = el("button", { type: "button", className: "grip", textContent: "⠿", title: "Drag to reorder" });
      grip.setAttribute("aria-label", "Move " + name(i).toLowerCase() + ": drag, or press the up and down arrow keys");
      grip.addEventListener("keydown", (e) => { const to = i + (e.key === "ArrowUp" ? -1 : e.key === "ArrowDown" ? 1 : 0);
        if (to === i) return; e.preventDefault(); if (to < 0 || to >= plan.keys.length) return;
        moveKey(i, to); plan.keys[to].row.querySelector(".grip").focus(); });
      k.row = el("li", { className: "key" }, el("span", { className: "thumb" }, k.thumb), el("div", { className: "what" }, el("div", { className: "name" }, k.nameEl, k.tagEl, grip), acts));
      list.append(k.row);
      if (last) return;
      if (i === plan.keys.length - 2) { const add = el("button", { type: "button", id: "rvAdd", textContent: "+ Add keyframe from current view" }); add.addEventListener("click", addKey); list.append(el("li", { className: "add" }, add)); }
      list.append(el("li", { className: "gap" }, el("span", { className: "line" }),
        el("label", {}, "Move for ", secsInput(plan.gaps[i], 0.1, `Seconds from ${name(i).toLowerCase()} to ${name(i + 1).toLowerCase()}`, (s) => { plan.gaps[i] = s; plan.timed = true; }), " seconds")));
    });
    $("rvHold").textContent = ""; $("rvHold").append("Hold the last frame for ", secsInput(plan.hold, 0, "Seconds to hold the last frame", (s) => { plan.hold = s; }), " seconds");
    refresh();
  }
  function refresh() {
    if (!plan) return;
    $("rvTotal").textContent = total().toFixed(1) + " s";
    $("rvPreview").textContent = preview ? "■ Stop" : "▶ Preview";
    $("rvGo").disabled = canEncode === false;
    $("rvNote").textContent = canEncode === false ? "This browser can't make MP4 video. Try a current Chrome, Edge or Safari. Preview still works."
      : `${fps} fps MP4 at full quality, about ${Math.max(1, Math.round(bitrate(W, H) * total() / 8e6))} MB, with your current sliders. Keep this tab in front while it renders.`;
    marks();
  }
  function marks() {
    const v = now();
    for (const k of plan.keys) { const on = !preview && sameView(k.v, v); k.row.classList.toggle("sel", on); k.tagEl.textContent = on ? "Current view" : k.tag; }
  }

  // ---- thumbnails: drawn between live frames, one at a time ----
  const staleThumbs = () => { for (const k of plan.keys) k.stale = true; };
  function drawThumb(k) {
    k.stale = false;
    const f = Math.min(80 / W, 72 / H), w = Math.round(2 * W * f), h = Math.round(2 * H * f);
    const pr = renderer.getPixelRatio(), size = [canvas.style.width, canvas.style.height], old = now(), lens = [camera.aspect, camera.fov];
    const live = [parseFloat(size[0]), parseFloat(size[1])];
    renderer.setPixelRatio(1); renderer.setSize(w, h, false);
    camera.aspect = W / H; camera.fov = app.fov(); camera.updateProjectionMatrix(); applyView(k.v, camera, controls.target);
    app.drawFull();
    k.thumb.width = w; k.thumb.height = h; k.thumb.style.width = w / 2 + "px"; k.thumb.style.height = h / 2 + "px";
    k.thumb.getContext("2d").drawImage(canvas, 0, 0);
    renderer.setPixelRatio(pr); renderer.setSize(live[0], live[1]);
    [camera.aspect, camera.fov] = lens; camera.updateProjectionMatrix(); applyView(old, camera, controls.target); window.__force = true;
  }

  // ---- preview ----
  const settle = () => { controls.enableDamping = false; controls.update(); controls.enableDamping = true; };   // drop any leftover drag momentum
  function startPreview() {
    settle();
    preview = { t0: performance.now(), path: makePath(plan.keys.map((k) => k.v), plan.gaps), from: now(), mode: app.perf.mode };
    if (app.perf.mode === "full") app.perf.mode = "auto";
    refresh();
  }
  function stopPreview(back = false) {             // stopping keeps the view, so a moment of the move can become a keyframe
    if (!preview) return;
    const p = preview; preview = null; app.perf.mode = p.mode; window.__force = true;
    if (back) applyView(p.from, camera, controls.target);
    refresh();
  }
  controls.addEventListener("start", () => stopPreview());

  // called at the start of every live frame; true while the preview drives the camera
  function tick() {
    if (!open || job) return false;
    if (preview) {
      const s = (performance.now() - preview.t0) / 1000;
      if (s >= total()) { stopPreview(true); return false; }
      applyView(preview.path(s), camera, controls.target);
      $("rvTotal").textContent = s.toFixed(1) + " / " + total().toFixed(1) + " s";
      return true;
    }
    const k = plan.keys.find((q) => q.stale); if (k) drawThumb(k);
    marks();
    return false;
  }

  // ---- rendering ----
  const setBusy = (on) => { dlg.classList.toggle("busy", on); for (const id of ["rvTop", "rvBody"]) $(id).inert = on; $("rvClose").disabled = on; controls.enabled = !on; };
  const left = (s) => s < 90 ? Math.round(s) + " s" : Math.round(s / 60) + " min";
  function place() {                               // while rendering, the canvas shows the video itself inside the outline
    const o = view().outline; Object.assign(canvas.style, { position: "fixed", left: o.x + "px", top: o.y + "px", width: o.w + "px", height: o.h + "px" });
  }
  async function render() {
    stopPreview(); settle();
    const path = makePath(plan.keys.map((k) => k.v), plan.gaps), old = now(), mode = app.perf.mode, say = (t) => { $("rvMsg").textContent = t; };
    blob = null; $("rvSave").hidden = true; $("rvBar").value = 0; say("Starting…"); setBusy(true);
    blobName = `${app.sceneName()}-${W}x${H}.mp4`;
    job = { renderer, camera, cancelled: false,
      begin() { app.stopLoop(); app.perf.mode = "full"; place(); },
      frame(s) { applyView(path(s), camera, controls.target); app.drawFull(); },
      progress(i, n, s) { $("rvBar").value = i / n; say(i < n ? `Frame ${i} of ${n}, about ${left(s)} left` : "Finishing the file…"); },
      end() { app.perf.mode = mode; Object.assign(canvas.style, { position: "", left: "", top: "" }); applyView(old, camera, controls.target); job = null; app.layout(); app.startLoop(); } };
    $("rvStop").onclick = () => { if (job) { job.cancelled = true; say("Stopping…"); } };
    let done = "";
    try {
      blob = await recordVideo(job, { W, H, fps, secs: total(), fov: app.fov() });
      done = await save();
    } catch (e) { done = e && e.message === "cancelled" ? "Rendering stopped." : "Rendering failed: " + (e && e.message || e); }
    job = null; setBusy(false); refresh();
    $("rvNote").textContent = done; $("rvSave").hidden = !blob;
  }
  async function save() {
    const mb = " (" + (blob.size / 1e6).toFixed(1) + " MB).", a = el("a", { href: URL.createObjectURL(blob), download: blobName });
    document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 60000);
    return "Done. " + blobName + " is in your downloads" + mb + (W + "x" + H === LOCK ? " On the phone, pick it under Wallpaper, then Lock screen." : "");
  }

  // ---- open and close ----
  function show() {
    opener = document.activeElement; open = true; app.stopOrbit(); settle();
    plan = plans[app.sceneName()] ||= newPlan();
    dlg.hidden = $("rvStage").hidden = false; document.body.classList.add("rendering");
    app.showFrame(false); app.layout(); staleThumbs(); draw(); checkSizes(); $("rvSize").focus({ preventScroll: true });
  }
  function hide() {
    if (job) return;
    stopPreview(); open = false; blob = null; $("rvSave").hidden = true;
    dlg.hidden = $("rvStage").hidden = true; document.body.classList.remove("rendering");
    app.showFrame(true); app.layout(); if (opener) opener.focus({ preventScroll: true });
  }
  $("rvClose").addEventListener("click", hide);
  addEventListener("keydown", (e) => { if (!open || e.key !== "Escape") return; if (drag) endDrag(false); else hide(); });
  $("rvPreview").addEventListener("click", () => preview ? stopPreview() : startPreview());
  $("rvGo").addEventListener("click", render);
  $("rvSave").addEventListener("click", async () => { if (blob) $("rvNote").textContent = await save(); });

  return { show, tick, view, place, isOpen: () => open, isRendering: () => !!job, blob: () => blob };
}

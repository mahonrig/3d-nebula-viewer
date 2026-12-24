// Nebulae made of splats plus a glow volume: the Crab (Hubble's photo spread over the measured 3D positions of the gas filaments,
// around a modelled inner glow) and NGC 1514 (Webb's photo spread through a 3D model; its volume carries its own colours, meta.rgb).
// Same outside interface as milkyway.js (load, clear, draw, tick, ui). Data: data/crab/, built by sim/crab/build.py and vol.py; data/ngc1514/, built by sim/ngc1514/build.py
import * as THREE from "three";

async function pixels(url) {
  const r = await fetch(url); if (!r.ok) throw new Error(url + " " + r.status);
  const b = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const c = new OffscreenCanvas(b.width, b.height), x = c.getContext("2d", { willReadFrequently: true });
  x.drawImage(b, 0, 0); return x.getImageData(0, 0, b.width, b.height);
}
const D = 4.6;                                             // the photo's viewpoint; the pulsar is at the origin, 1 = the photo's width
const QV = `out vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;
// the inner glow (light from particles streaming off the pulsar): a volume whose every head-on column adds up to the photo's glow
const GLOW = `precision highp float; precision highp sampler3D;
uniform sampler3D uEmis; uniform sampler2D uGlow; uniform mat4 uInv; uniform vec3 uCam, uZE; uniform vec2 uPsr; uniform float uStep, uK, uGM; in vec2 vUv; out vec4 o;
void main() {
  vec4 w = uInv * vec4(vUv * 2.0 - 1.0, 1.0, 1.0); vec3 d = normalize(w.xyz / w.w - uCam);
  vec3 lo = vec3(-0.62, -0.62, uZE.x), hi = vec3(0.62, 0.62, uZE.y), a = (lo - uCam) / d, b = (hi - uCam) / d, mn = min(a, b), mx = max(a, b);
  float t0 = max(max(mn.x, mn.y), max(mn.z, 0.0)), t1 = min(min(mx.x, mx.y), mx.z); vec3 L = vec3(0.0);
  if (t1 > t0) { float n = ceil((t1 - t0) / uStep), dt = (t1 - t0) / n, j = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    for (float i = 0.0; i < n; i += 1.0) { vec3 p = uCam + d * (t0 + (i + j) * dt); float k = 4.6 / (4.6 - p.z);
      vec2 uv = vec2(uPsr.x + p.x * k, uPsr.y - p.y * k); if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) continue;
      float e = textureLod(uEmis, vec3(uv, (p.z - uZE.x) / (uZE.y - uZE.x)), 0.0).r; if (e < 0.004) continue;
      vec3 g = textureLod(uGlow, uv, 0.0).rgb; L += g * g * (e * e * dt); } }
  o = vec4(L * uGM * uZE.z * uK, 1.0); }`;
// the same for a volume that carries its own colours
const GLOWRGB = GLOW.replace(/float e = [\s\S]*?\(e \* e \* dt\);/, "vec3 e = textureLod(uEmis, vec3(uv, (p.z - uZE.x) / (uZE.y - uZE.x)), 0.0).rgb; L += e * e * dt;");
// Each splat is a small patch of a sheet: its photo pixel, tilted to follow how the depth changes from pixel to pixel (aT.xy), plus a little thickness (aT.z).
// Head-on that tilt cannot be seen, so the photo stays as it is; from the side the patches join into threads and sheets instead of separate dots.
const SPLATV = `precision highp float; in vec4 aC; in vec3 aT; out vec3 vC; out vec2 vP; flat out vec3 vQ;
uniform mat4 uVP; uniform float uPx, uW, uK, uGrow; uniform vec2 uLR, uHalf;
vec2 onScreen(vec3 a) { vec4 A = uVP * vec4(a, 0.0); return (A.xy * gl_Position.w - gl_Position.xy * A.w) / (gl_Position.w * gl_Position.w) * uHalf; }
void main() { gl_Position = uVP * vec4(position, 1.0); float w = gl_Position.w, k = (${D.toFixed(1)} - position.z) / ${D.toFixed(1)}, sg = aC.a * 8.02 / uW, sp = sg * k * uPx / max(w, 1e-3);
  vec3 c = mix(vec3(0.0), uLR.x * exp((aC.rgb * 255.0 - 1.0) / 254.0 * uLR.y), step(0.002, aC.rgb)), ray = vec3(-position.xy / (k * ${D.toFixed(1)}), 1.0);
  vec2 t = (aT.xy * 255.0 - 127.5) / 127.0; t = 8.0 * t * abs(t);
  vec2 a = onScreen(sg * (vec3(k, 0.0, 0.0) + t.x * ray)), b = onScreen(sg * (vec3(0.0, -k, 0.0) + t.y * ray)), d = onScreen(ray * (aT.z * aT.z * 12.0 / uW));
  vec3 q = (vec3(a.x * a.x, a.x * a.y, a.y * a.y) + vec3(b.x * b.x, b.x * b.y, b.y * b.y) + vec3(d.x * d.x, d.x * d.y, d.y * d.y)) * uGrow + vec3(0.09, 0.0, 0.09);
  float det = max(q.x * q.z - q.y * q.y, 1e-6), big = sqrt(0.5 * (q.x + q.z + sqrt((q.x - q.z) * (q.x - q.z) + 4.0 * q.y * q.y)));
  vC = c * 0.3248 * uK * sp * sp * uGrow / sqrt(det) * smoothstep(0.04, 0.2, w);
  float sz = clamp(ceil(big * 5.0), 2.0, 96.0), f = min(1.0, sz / (big * 4.0)); f *= f; vQ = vec3(q.z, -q.y, q.x) / det / f; vP = vec2(sz); gl_PointSize = sz;
  if (w < 0.04 || max(vC.r, max(vC.g, vC.b)) < 0.0004) gl_Position = vec4(2.0, 2.0, 2.0, 1.0); }`;
const SPLATF = `precision highp float; in vec3 vC; in vec2 vP; flat in vec3 vQ; out vec4 o; void main() { vec2 q = (gl_PointCoord - 0.5) * vP.x; q.y = -q.y;
  float e = vQ.x * q.x * q.x + 2.0 * vQ.y * q.x * q.y + vQ.z * q.y * q.y; if (e > 9.0) discard; o = vec4(vC * exp(-0.5 * e), 1.0); }`;
// stars keep their size on screen, whatever their distance; the brightest get Hubble's four spikes
const STARV = `precision highp float; in vec4 aC; out vec4 vC; out float vR; uniform mat4 uVP; uniform float uPx, uW, uK, uBig;
void main() { gl_Position = uVP * vec4(position, 1.0); float r0 = 1.05 * uPx / ${D.toFixed(1)} / uW, big = smoothstep(1.95, 2.0, aC.a), r = max(0.7, r0) * mix(1.0, uBig, big), e = mix(min(1.0, r0 * r0 / (r * r) * 1.6), 1.0, big);
  vC = vec4(aC.rgb * (aC.a * mix(1.0, 0.55, big)) * uK * e, big * clamp(0.62 * (aC.a - 2.2), 0.05, 1.0)); vR = big > 0.0 ? 28.0 : 8.0; gl_PointSize = r * vR; if (gl_Position.w < 0.05) gl_Position = vec4(2.0, 2.0, 2.0, 1.0); }`;
const STARF = `precision highp float; in vec4 vC; in float vR; uniform float uSix; out vec4 o; float ray(vec2 q, float a, float l) { vec2 d = vec2(cos(a), sin(a)); return exp(-abs(q.x * d.y - q.y * d.x) * 2.2 - abs(dot(q, d)) * l); }
void main() { vec2 q = (gl_PointCoord - 0.5) * vR; float r = length(q), b = vC.a;
  float f = exp(-0.5 * r * r / (1.0 + 1.6 * b)); if (b > 0.0) f += b * (0.05 * exp(-r * 0.35) + 0.28 * (uSix > 0.5 ? ray(q, 0.0, 0.3) + ray(q, 1.0472, 0.24) + ray(q, 2.0944, 0.24) + 0.7 * ray(q, 1.5708, 0.24)
    : exp(-abs(q.x) * 2.2 - abs(q.y) * 0.24) + exp(-abs(q.y) * 2.2 - abs(q.x) * 0.24))) * (1.0 - smoothstep(10.0, 14.0, r));
  o = vec4(vC.rgb * f, 1.0); }`;
const COPYF = `precision highp float; uniform sampler2D uT; in vec2 vUv; out vec4 o; void main() { o = vec4(texture(uT, vUv).rgb, 1.0); }`;
const OUTF = `precision highp float; uniform sampler2D uT; uniform float uExp; in vec2 vUv; out vec4 o; void main() { vec3 c = 1.0 - exp(-texture(uT, vUv).rgb * uExp);
  o = vec4(c + (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0, 1.0); }`;
const FINE = 0.008, COARSE = 0.018;

export function createCrab(renderer) {
  const gl = renderer.getContext(); gl.getExtension("EXT_color_buffer_float"); gl.getExtension("EXT_color_buffer_half_float"); gl.getExtension("EXT_float_blend");
  const quadScene = new THREE.Scene(), quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2)); quad.frustumCulled = false; quadScene.add(quad);
  const qcam = new THREE.Camera(), ui = { exp: 1, glow: 1, fil: 1, stars: 1, frame: false };
  const raw = (vs, fs, uniforms, extra) => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: vs, fragmentShader: fs, uniforms, depthTest: false, depthWrite: false, blending: THREE.NoBlending, ...extra });
  const add = { blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, transparent: true };
  const V = (v) => ({ value: v });
  const glow = raw(QV, GLOW, { uEmis: V(null), uGlow: V(null), uInv: V(new THREE.Matrix4()), uCam: V(new THREE.Vector3()), uZE: V(new THREE.Vector3()), uPsr: V(new THREE.Vector2()), uStep: V(FINE), uK: V(1), uGM: V(1) });
  const vpm = V(new THREE.Matrix4()), px = V(1), wu = V(1932);
  const splat = raw(SPLATV, SPLATF, { uVP: vpm, uPx: px, uW: wu, uK: V(1), uGrow: V(1), uLR: V(new THREE.Vector2()), uHalf: V(new THREE.Vector2()) }, add), star = raw(STARV, STARF, { uVP: vpm, uPx: px, uW: wu, uK: V(1), uSix: V(0), uBig: V(1) }, add);
  const glowRgb = raw(QV, GLOWRGB, glow.uniforms); let glowMat = glow;
  const copy = raw(QV, COPYF, { uT: V(null) }), out = raw(QV, OUTF, { uT: V(null), uExp: V(1) });
  const g = new THREE.BufferGeometry(), sg = new THREE.BufferGeometry(); let n = 0, loaded = false, last = "", rough = false, rt = null, accum = null, frameLine = null;
  const pts = new THREE.Points(g, splat), spts = new THREE.Points(sg, star); pts.frustumCulled = spts.frustumCulled = false;
  const sA = new THREE.Scene(), sB = new THREE.Scene(), over = new THREE.Scene(); sA.add(pts); sB.add(spts);
  const pass = (mat, target) => { quad.material = mat; renderer.setRenderTarget(target); renderer.render(quadScene, qcam); };

  function clear() {
    loaded = false; for (const u of [glow.uniforms.uEmis, glow.uniforms.uGlow]) { u.value?.dispose(); u.value = null; }
    for (const o of [g, sg]) { o.dispose(); for (const k of Object.keys(o.attributes)) o.deleteAttribute(k); }
    rt?.dispose(); accum?.dispose(); rt = accum = null; if (frameLine) { over.remove(frameLine); frameLine.geometry.dispose(); frameLine.material.dispose(); frameLine = null; }
  }
  async function load(id, keep) {
    const dir = `./data/${id}/`, meta = await (await fetch(dir + "meta.json")).json();
    const [em, gm, sp] = await Promise.all(["emis.png", meta.rgb ? null : "glow.png", meta.file || "splats.png"].map((f) => f && pixels(dir + f)));
    if (!keep()) return false;
    clear(); const { N, NZ, PSR } = meta, ch = meta.rgb ? 4 : 1, vol = new Uint8Array(N * N * NZ * ch); let j = 0;
    for (let z = 0; z < NZ; z++) for (let y = 0; y < N; y++) { let i = (((z >> 4) * N + y) * em.width + (z & 15) * N) * 4; for (let x = 0; x < N; x++, i += 4) for (let c = 0; c < ch; c++) vol[j++] = em.data[i + c]; }
    const t3 = new THREE.Data3DTexture(vol, N, N, NZ); t3.format = meta.rgb ? THREE.RGBAFormat : THREE.RedFormat; t3.minFilter = t3.magFilter = THREE.LinearFilter; t3.unpackAlignment = 1; t3.needsUpdate = true;
    let t2 = null; if (gm) { t2 = new THREE.DataTexture(new Uint8Array(gm.data.buffer), gm.width, gm.height, THREE.RGBAFormat); t2.minFilter = t2.magFilter = THREE.LinearFilter; t2.needsUpdate = true; }
    glowMat = meta.rgb ? glowRgb : glow; star.uniforms.uSix.value = meta.spikes === 6 ? 1 : 0; star.uniforms.uBig.value = meta.big ?? 1;
    const u = glow.uniforms; u.uEmis.value = t3; u.uGlow.value = t2; u.uZE.value.set(meta.Z0, meta.Z1, meta.EM); u.uPsr.value.fromArray(PSR); u.uGM.value = meta.GM ?? 1; wu.value = meta.W;
    splat.uniforms.uLR.value.set(meta.lo, Math.log(meta.hi / meta.lo));
    // splats come as byte planes, in photo order; they are stored shuffled, so that drawing only the first part still covers everything
    n = meta.n; const S = sp.data, cells = meta.hp * sp.width, pos = new Float32Array(n * 3), col = new Uint8Array(n * 4), til = new Uint8Array(n * 3);
    const at = (plane, i) => S[(plane * cells + (i % cells)) * 4 + Math.floor(i / cells)];
    const place = (u_, v_, z, a, o) => { const k = (D - z) / D; a[o] = (u_ - PSR[0]) * k; a[o + 1] = (PSR[1] - v_) * k; a[o + 2] = z; };
    let step = Math.floor(n * 0.6180339887) | 1; const gcd = (a, b) => (b ? gcd(b, a % b) : a); while (gcd(step, n) !== 1) step += 2;
    for (let i = 0, q = 0; i < n; i++, q = (q + step) % n) {
      const f = (p) => (at(p, i) * 256 + at(p + 1, i)) / 65535;
      place(f(0) * 1.6 - 0.3, f(2) * 1.6 - 0.3, f(4) * 1.4 - 0.7, pos, q * 3);
      col[q * 4] = at(6, i); col[q * 4 + 1] = at(7, i); col[q * 4 + 2] = at(8, i); col[q * 4 + 3] = at(9, i);
      til[q * 3] = at(10, i); til[q * 3 + 1] = at(11, i); til[q * 3 + 2] = at(12, i);
    }
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("aC", new THREE.BufferAttribute(col, 4, true)); g.setAttribute("aT", new THREE.BufferAttribute(til, 3, true));
    // the photo's stars, the star at the centre (the pulsar, for the Crab), and invented faint stars all around (never inside the photo's view)
    const NF = 42000, ns = meta.stars.length + 1, sp3 = new Float32Array((ns + NF) * 3), sc = new Float32Array((ns + NF) * 4);
    meta.stars.forEach(([a, b, z, f, r, gg, bb], i) => { place(a, b, z, sp3, i * 3); sc.set([r, gg, bb, f], i * 4); });
    sc.set(meta.star || [0.85, 0.93, 1, 1.9], (ns - 1) * 4);
    let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647; let m = ns;
    while (m < ns + NF) { const R = 5 + 9 * rnd(), c = 2 * rnd() - 1, s = Math.sqrt(1 - c * c), h = 6.2832 * rnd(), x = R * s * Math.cos(h), y = R * s * Math.sin(h), z = R * c, k = D / (D - z);
      if (z < D && Math.abs(x * k) < 0.62 && Math.abs(y * k) < 0.62) continue; const w = rnd();
      sp3.set([x, y, z], m * 3); sc.set([0.75 + 0.25 * w, 0.85, 1.05 - 0.3 * w, 0.06 + 1.5 * Math.pow(rnd(), 9)], m * 4); m++; }
    sg.setAttribute("position", new THREE.BufferAttribute(sp3, 3)); sg.setAttribute("aC", new THREE.BufferAttribute(sc, 4));
    const c = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]].map(([a, b]) => new THREE.Vector3(a - PSR[0], PSR[1] - b, 0));
    frameLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints(c), new THREE.LineDashedMaterial({ color: 0x6688aa, dashSize: 0.02, gapSize: 0.015, transparent: true, opacity: 0.6, depthTest: false }));
    frameLine.computeLineDistances(); over.add(frameLine); loaded = true; last = ""; return true;
  }
  // k: size of the glow image relative to half the screen; part: share of the splats drawn (each grows to make up for the rest)
  function draw(camera, step = FINE, k = 1, frame = ui.frame, part = 1) {
    if (!loaded) return; const s = renderer.getDrawingBufferSize(new THREE.Vector2()), auto = renderer.autoClear; renderer.autoClear = false;
    const mk = (w, h) => new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, depthBuffer: false });
    if (!accum || accum.width !== s.x || accum.height !== s.y) { accum?.dispose(); accum = mk(s.x, s.y); }
    const w = Math.max(1, Math.round(s.x / 2 * k)), h = Math.max(1, Math.round(s.y / 2 * k)); if (!rt) rt = mk(w, h); else if (rt.width !== w || rt.height !== h) rt.setSize(w, h);
    camera.updateMatrixWorld(); vpm.value.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse); const u = glow.uniforms;
    u.uInv.value.copy(vpm.value).invert(); u.uCam.value.setFromMatrixPosition(camera.matrixWorld); u.uStep.value = step; u.uK.value = ui.glow;
    px.value = s.y / (2 * Math.tan((camera.fov * Math.PI) / 360)); splat.uniforms.uHalf.value.set(s.x / 2, s.y / 2); splat.uniforms.uK.value = ui.fil; splat.uniforms.uGrow.value = 1 / part; star.uniforms.uK.value = ui.stars; out.uniforms.uExp.value = ui.exp;
    pass(glowMat, rt); copy.uniforms.uT.value = rt.texture; pass(copy, accum); renderer.setRenderTarget(accum);
    if (ui.fil > 0) { g.setDrawRange(0, Math.floor(n * part)); renderer.render(sA, qcam); }
    if (ui.stars > 0) renderer.render(sB, qcam);
    out.uniforms.uT.value = accum.texture; pass(out, null); if (frame && frameLine) renderer.render(over, camera);
    renderer.autoClear = auto;
  }
  function tick(camera, PERF, force) {
    const key = camera.matrixWorld.elements.map((v) => v.toFixed(5)).join() + camera.aspect.toFixed(4) + renderer.domElement.width;
    const moved = key !== last; if (!moved && !force && !rough) return;
    if (PERF.mode === "full" || (!moved && PERF.mode !== "fast")) { draw(camera); PERF.state = "sharp"; rough = false; }
    else { const q = PERF.scale; draw(camera, COARSE, Math.max(0.4, Math.min(1, q)), ui.frame, Math.max(0.3, Math.min(1, q * 1.6))); PERF.state = "moving"; rough = PERF.mode !== "fast"; }
    PERF.drew = true; last = key;
  }
  return { ui, load, clear, draw, tick, frameLine: null, stars: () => n };
}

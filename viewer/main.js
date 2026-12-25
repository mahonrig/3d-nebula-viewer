import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { createRenderDialog } from "./renderdialog.js";
import { createMilkyWay, mwFov, MW_HOME } from "./milkyway.js";
import { createCrab } from "./crab.js";

const $ = (id) => document.getElementById(id);
const qs = new URLSearchParams(location.search);
const D = 4.6, FOV = 30;
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.setClearColor(0x000000, 1);
document.body.prepend(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(FOV, innerWidth / innerHeight, 0.01, 100);
camera.position.set(0, 0, D);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.dampingFactor = 0.08;
// the damped ease-out after a drag is per frame, so at low frame rates it drifts on for seconds and keeps the
// view "moving" (low resolution). Let it coast briefly, then stop it so the sharp image can be drawn
let dragging = false, coastTimer = 0;
controls.addEventListener("start", () => { dragging = true; clearTimeout(coastTimer); });
controls.addEventListener("end", () => { dragging = false; clearTimeout(coastTimer);
  coastTimer = setTimeout(() => { if (!dragging) { controls.enableDamping = false; controls.update(); controls.enableDamping = true; } }, 400); });
controls.minDistance = 1.2; controls.maxDistance = 9;
let auto = false, t0 = performance.now();
// auto orbit circles the current focal point at the current distance, starting from the current angle
const orbit = { r: D, az: 0, el: 0 };
function startOrbit() {
  const o = camera.position.clone().sub(controls.target);
  orbit.r = o.length(); orbit.el = Math.asin(Math.max(-1, Math.min(1, o.y / orbit.r))); orbit.az = Math.atan2(o.x, o.z);
  t0 = performance.now();
}
// rendering speed: "auto" draws the gas at an adaptive lower resolution while the view moves and fills in the
// full-quality image once it rests; "full" always draws full quality (slow); "fast" never refines
const PERF = { mode: qs.has("bench") ? "full" : (qs.get("quality") || "auto"), scale: 0.6, minScale: 0.2, maxScale: 1,
  targetMs: 1000 / (qs.has("fps") ? +qs.get("fps") : 30), motionStep: qs.has("mstep") ? +qs.get("mstep") : 1.5,
  restMs: 150, stripMs: 45, frameMs: 33, state: "", fps: 0 };
window.__perf = PERF;
if (qs.has("az")) {
  const az = +qs.get("az"), el = +(qs.get("el") || 0), dd = +(qs.get("dist") || D);
  camera.position.set(dd * Math.sin(az) * Math.cos(el), dd * Math.sin(el), dd * Math.cos(az) * Math.cos(el));
  camera.lookAt(0, 0, 0);
}

const frag = /* glsl */`
precision highp float; precision highp sampler3D;
uniform sampler3D uVol, uOcc, uDet, uDF, uDetV; uniform float uDetScene, uDetBox; uniform sampler2D uFine, uSyn, uN1, uN2, uBM, uDetW; uniform float uDetMix;
uniform float uBScale, uBZ, uBOn, uBAlb, uBOff, uBK, uBBase, uBLod, uBNorm, uBNMin, uBNMax;
uniform float uMode;
uniform sampler2D uLanes; uniform float uLK, uLAlb, uLOff, uLThk;
uniform float uStep, uJitOff;
uniform vec4 uExt; // U0, U1, V0, V1
uniform float uDc, uH, uFS, uFineOn, uDetOn, uDetScale, uDetAmp, uDetK, uFZ, uFQ, uFMin;
float erfA(float x) { float x2 = x * x, k = 0.147; return sign(x) * sqrt(1.0 - exp(-x2 * (1.27324 + k * x2) / (1.0 + k * x2))); }
uniform float uE0, uLogR, uXmax, uSteps, uExp, uDust, uScale;
#ifdef NORM
varying vec2 vUv;
#else
varying vec3 vWorld;
#endif
vec3 dec(vec3 v) { return uE0 * (exp(v * uLogR) - 1.0); }
vec2 photoUV(vec3 p) { float pr = uDc / (uDc - p.z); return vec2(p.x * pr + 0.5, p.y * pr / uH + 0.5); }
// small-scale 3D structure (mean 1): multiplies the gas so it stays sharp from the side. With several styles
// (one per channel: smooth / fibrous, grainy, knotty), the photo's style map picks the blend along each line of
// sight. It is constant along z, so the head-on renormalisation still makes the photo match exactly
float detailLog(vec3 p) {
  vec4 t = texture(uDet, p * uDetScale + 0.5);
  if (uDetScene > 0.5) {   // whole-scene trained volume (no repeats) + a fine repeating grain
    float v = all(lessThan(abs(p), vec3(uDetBox))) ? texture(uDetV, p / (2.0 * uDetBox) + 0.5).r * 6.5 - 4.0 : 0.0;
    return uDetAmp * (v + t.r * 6.5 - 4.0);
  }
  float v = uDetMix > 0.5 ? dot(texture(uDetW, photoUV(p)).rgb, t.rgb) : t.r;
  return uDetAmp * (v * 6.5 - 4.0);
}
// dust bands: thin winding filaments of dust (a 3D texture, mean 1) gathered where the photo is dusty
// (bm.r, blurred) and spread through the depth of the gas around bm.g, so they cross it at many depths
float dustK(float tau, float zc, vec3 p, vec2 ue) {
  float zz = (p.z - zc) / uBZ;
  if (abs(zz) > 3.0) return 0.0;
  // even out the head-on column (see the dust pass); limited, so sparse columns aren't boosted into streaks
  // fade out toward the edges of the extended frame and of the gas cube, so the band layer has no straight edge
  // (it showed against the background sky)
  vec3 ap = abs(p);
  float ef = smoothstep(0.0, 0.12, min(min(ue.x, 1.0 - ue.x), min(ue.y, 1.0 - ue.y)))
           * smoothstep(1.0, 0.7, max(ap.x, max(ap.y, ap.z))) * smoothstep(1.3, 0.9, length(p));
  if (ef <= 0.0) return 0.0;
  float nrm = ef * (uBNorm > 0.5 ? clamp(textureLod(uBM, ue, uBLod).b / max(texture(uBM, ue).b, 1e-4), uBNMin, uBNMax) : 1.0);
  return nrm * (uBBase + tau) * exp(texture(uDF, p * uBScale + 0.5).r * 6.5 - 4.0 - 0.5 * zz * zz);
}
// the photo's own dust lanes as tubes: each lane pixel holds its head-on optical depth, the depth of the
// tube's centre (wandering along the lane) and its half-thickness. Returns the optical depth along pa..pb,
// sub-sampled so thin lanes are not stepped over; along z each piece is integrated exactly (erf)
// the fine layer is a thin shell (sigma uFZ) around its fitted depth: average its Gaussian over the whole ray
// step (erf) instead of sampling it at one point, which aliased into a diagonal moire with the per-pixel jitter
float shellW(float zz, float dzz) {
  float h = 0.5 * abs(dzz);
  if (h < 0.05) return exp(-0.5 * zz * zz);
  return 1.25331 * (erfA((zz + h) * 0.70711) - erfA((zz - h) * 0.70711)) / (2.0 * h);
}
float laneTau(vec3 pa, vec3 pb) {
  vec3 pm = 0.5 * (pa + pb); vec2 um = photoUV(pm);
  if (um.x < 0.0 || um.x > 1.0 || um.y < 0.0 || um.y > 1.0) return 0.0;
  vec3 c = texture(uLanes, um).rgb;
  if (c.b < 0.05 || abs(pm.z - (c.g * 2.0 - 1.0 + uLOff)) > 0.1 * uLThk + 0.5 * abs(pb.z - pa.z)) return 0.0;
  vec3 dp = (pb - pa) / 12.0; float ds = length(dp), od = 0.0;
  for (int j = 0; j < 12; j++) {
    vec3 q0 = pa + dp * float(j), q1 = q0 + dp;
    vec3 l = texture(uLanes, photoUV(0.5 * (q0 + q1))).rgb;
    if (l.r <= 0.0) continue;
    float tau = l.r * 2.0, s = max(l.b * 0.024, 0.0025) * uLThk, z0 = l.g * 2.0 - 1.0 + uLOff;
    float a = (q0.z - z0) / s, b = (q1.z - z0) / s;
    if (abs(b - a) > 0.3) od += tau * 0.5 * abs(erfA(b * 0.70711) - erfA(a * 0.70711)) * ds / abs(q1.z - q0.z);
    else { float zz = 0.5 * (a + b); od += tau * exp(-0.5 * zz * zz) * 0.39894 / s * ds; }
  }
  return od;
}
void main() {
#ifdef NORM
  // head-on ray through this cell of the projective grid
  vec3 o = vec3(0.0, 0.0, uDc);
  vec2 uvg = vec2(mix(uExt.x, uExt.y, vUv.x), mix(uExt.z, uExt.w, vUv.y));
  vec3 d = normalize(vec3(uvg.x - 0.5, (uvg.y - 0.5) * uH, 0.0) - o);
#else
  vec3 o = cameraPosition, d = normalize(vWorld - cameraPosition);
#endif
  vec3 inv = 1.0 / d, ta = (vec3(-1.0) - o) * inv, tb = (vec3(1.0) - o) * inv;
  vec3 tmin = min(ta, tb), tmax = max(ta, tb);
  float t0 = max(max(tmin.x, tmin.y), max(tmin.z, 0.0)), t1 = min(min(tmax.x, tmax.y), tmax.z);
#ifdef NORM
  if (t1 <= t0) { gl_FragColor = vec4(1.0); return; }
  float len = t1 - t0, n = min(ceil(len / (0.5 * uStep)), 1800.0), dt = len / n;
  float jit = 0.5;
  vec3 L0 = vec3(0.0), L1 = vec3(0.0); float T0 = 1.0, T1 = 1.0, T = 1.0, C = 0.0, Tl = 1.0, Wc = 0.0; bool passed = false;
#else
  if (t1 <= t0) discard;
  float len = t1 - t0, n = min(ceil(len / uStep), 900.0), dt = len / n;
  // per-pixel ray offset: white noise, shifted by uJitOff for each of the passes that are averaged at rest, so every
  // pixel's offsets are evenly spread. One fixed offset showed circular bands; interleaved gradient a diagonal moire
  float jit = fract(fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) + uJitOff);
  vec3 L = vec3(0.0); float T = 1.0;
#endif
  float t = t0 + jit * dt;
#ifndef NORM
  // the photo's own fine detail is a 2D picture: it reads fully near the photo's viewpoint and gives way to
  // the 3D detail as the view turns, so it does not show as streaks along the photo's line of sight
  vec3 pe = o + d * t0;
  float ca = dot(d, normalize(pe - vec3(0.0, 0.0, uDc)));
  float fineW = mix(uFMin, 1.0, smoothstep(0.70, 0.985, ca));
#endif
  for (int i = 0; i < 1800; i++) {
#ifdef NORM
    if (t >= t1 || T1 < 0.0005) break;
#else
    if (t >= t1 || T < 0.003) break;
#endif
    vec3 p = o + d * t;
    if (texture(uOcc, p * 0.5 + 0.5).r < 0.5) { t += 4.0 * dt; continue; }
    vec4 v = texture(uVol, p * 0.5 + 0.5);
    float k = v.a * v.a * uXmax * uDust;
    // the simulated dust fades out toward the edges of its cube (rounded), so it doesn't cut a box-shaped
    // silhouette out of the background sky
    vec3 ap = abs(p); k *= smoothstep(1.0, 0.75, max(ap.x, max(ap.y, ap.z))) * smoothstep(1.3, 0.95, length(p));
    float pr = uDc / (uDc - p.z);
    vec2 uv = vec2(p.x * pr + 0.5, p.y * pr / uH + 0.5);
    vec2 ue = vec2((uv.x - uExt.x) / (uExt.y - uExt.x), (uv.y - uExt.z) / (uExt.w - uExt.z));
    bool inExt = ue.x > 0.0 && ue.x < 1.0 && ue.y > 0.0 && ue.y < 1.0;
    float dl = uDetOn > 0.5 ? detailLog(p) : 0.0, dd = exp(dl), ddK = exp(uDetK * dl);
    vec3 e = dec(v.rgb);
    // the photo's own fine detail (inside the frame) and invented detail (outside): spread through the gas
    // around its fitted depth, following the emission and the 3D detail, so it has thickness from the side
    vec3 fr = vec3(0.0); float g = 0.0, fa = 0.0;
#ifdef NORM
    if (inExt) {
      float din = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
      float wi = clamp(din / 0.02, 0.0, 1.0);
      vec4 fi = wi > 0.0 ? texture(uFine, uv) : vec4(0.0);
      vec4 fs = wi < 1.0 ? texture(uSyn, ue) : vec4(0.0);
      fr = wi * fi.rgb + (1.0 - wi) * fs.rgb; fa = mix(fs.a, fi.a, wi);
      float zz = (p.z - fa) / uFZ;
      g = (dot(e, vec3(0.2126, 0.7152, 0.0722)) * exp(uFQ * dl) + 0.05 * uScale) * shellW(zz, d.z * dt / uFZ);
    }
#else
    vec4 n1 = vec4(1.0), n2 = vec4(0.0);
    if (inExt) { n1 = texture(uN1, ue); n2 = texture(uN2, ue); }
    float kd = 0.0;
    if (uBOn > 0.5 && inExt) kd = uBK * dustK(n1.a, n2.a + uBOff, p, ue);   // blurred dustiness rides in n1.a
    if (uFineOn > 0.5 && inExt) {
      float zz = (p.z - n2.a) / uFZ;
      g = (dot(e, vec3(0.2126, 0.7152, 0.0722)) * exp(uFQ * dl) + 0.05 * uScale) * shellW(zz, d.z * dt / uFZ);
    }
#endif
#ifdef NORM
    if (!passed && p.z < fa) { Tl = T0; passed = true; }
    float kd = 0.0;
    if (uMode > 0.5 && uBOn > 0.5 && inExt) kd = uBK * dustK(textureLod(uBM, ue, uBLod).r, texture(uBM, ue).g, p, ue);
    float ol = (uMode > 0.5 && uLK > 0.0) ? uLK * laneTau(p - 0.5 * dt * d, p + 0.5 * dt * d) : 0.0;
    vec3 ed = uBAlb * kd * e * 0.1 * vec3(1.0, 0.55, 0.3) + uLAlb * (ol / dt) * e * 0.1 * vec3(1.0, 0.5, 0.25);
    C += T1 * g * dt;
    L0 += T0 * e * dt; T0 *= exp(-k * dt);
    L1 += T1 * (e * dd + ed) * dt; T1 *= exp(-(k * ddK + kd) * dt - ol);
    T = min(T0, T1);
#else
    // head-on, every line of sight keeps its brightness: the detail is renormalised per photo pixel
    // head-on, every line of sight keeps its brightness: the detail is renormalised with a smooth per-pixel
    // gain (n1), and what that misses goes, with the photo's own fine detail, into gas near its fitted depth (n2)
    vec3 R = uDetOn > 0.5 ? n1.rgb : vec3(1.0);
    float ol = uLK > 0.0 ? uLK * laneTau(p - 0.5 * dt * d, p + 0.5 * dt * d) : 0.0;   // the photo's lanes as tubes
    vec3 ed = uBAlb * kd * e * 0.1 * vec3(1.0, 0.55, 0.3) + uLAlb * (ol / dt) * e * 0.1 * vec3(1.0, 0.5, 0.25);
    L += T * (e * dd * R + ed + n2.rgb * (g * fineW)) * dt;
    T *= exp(-(k * ddK + kd) * dt - ol);
#endif
    t += dt;
  }
#ifdef NORM
  if (!passed) Tl = T0;
  // head-on sums, scaled by uScale to suit half floats: pass 0 = undetailed gas and the light reaching us
  // from the fine layer's depth; pass 1 = detailed gas and the weight of the spread-out fine detail
  gl_FragColor = uMode < 0.5 ? vec4(L0 / uScale, Tl) : vec4(L1 / uScale, C / uScale);
#else
  L = max(L, vec3(0.0));
  vec3 m = asinh(L / uScale * 3.0 * uExp) / asinh(3.0);
  m = pow(clamp(m, 0.0, 1.0), vec3(0.9));
  gl_FragColor = vec4(m, 1.0 - T);      // display-referred, premultiplied over black
#endif
}`;



// where the photo's fine detail darkens the gas (its dust lanes), and the depth generated dust bands sit around
const dustFrag = /* glsl */`
precision highp float;
precision highp sampler3D;
uniform sampler2D uA, uFine, uSyn; uniform sampler3D uDF; uniform float uInvScale, uBOff, uBA, uBThr, uBScale, uBZ, uDc, uH; uniform vec4 uExt;
varying vec2 vUv;
void main() {
  vec4 a = texture(uA, vUv);
  vec2 uv = vec2(mix(uExt.x, uExt.y, vUv.x), mix(uExt.z, uExt.w, vUv.y));
  float din = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
  float wi = clamp(din / 0.02, 0.0, 1.0);
  vec4 fi = wi > 0.0 ? texture(uFine, uv) : vec4(0.0);
  vec4 fs = wi < 1.0 ? texture(uSyn, vUv) : vec4(0.0);
  vec3 fr = (wi * fi.rgb + (1.0 - wi) * fs.rgb) * uInvScale; float fa = mix(fs.a, fi.a, wi);
  vec3 lw = vec3(0.2126, 0.7152, 0.0722);
  float l0 = dot(a.rgb, lw), dark = min(dot(fr, lw) * a.a, 0.0);
  float f = clamp((l0 + dark) / max(l0, 1e-6), 0.02, 1.0);
  // how dusty this part of the photo is (blurred later through the mipmaps): the generated bands gather there
  // only where there is gas to darken: faint sky gives meaningless ratios
  float tau = min(max(-log(f) - uBThr, 0.0), 2.0) * smoothstep(0.03, 0.2, l0);
  float zc = fa + uBOff;
  // how much band filament each head-on line of sight crosses (mean of the filament density, weighted by the
  // bands' depth profile): bands are scaled by its local average over this, so head-on they darken the photo
  // smoothly and need no sharp compensation that would show, displaced, when the view tilts
  float C = 0.0, W = 0.0;
  for (int i = 0; i < 32; i++) {
    float zz = -3.0 + 6.0 * (float(i) + 0.5) / 32.0, z = zc + zz * uBZ, pr = uDc / (uDc - z), w = exp(-0.5 * zz * zz);
    vec3 p = vec3((uv.x - 0.5) / pr, (uv.y - 0.5) * uH / pr, z);
    C += w * exp(texture(uDF, p * uBScale + 0.5).r * 6.5 - 4.0); W += w;
  }
  gl_FragColor = vec4(tau, zc, C / W, 1.0);
}`;

const combFrag = /* glsl */`
precision highp float;
uniform sampler2D uA, uB, uBL, uFine, uSyn, uBM; uniform float uLod, uMode, uH, uInvScale, uBLod; uniform vec4 uExt;
varying vec2 vUv;
void main() {
  vec4 a = texture(uA, vUv), b = texture(uBL, vUv);
  vec3 as_ = textureLod(uA, vUv, uLod).rgb, bs = textureLod(uB, vUv, uLod).rgb;
  // smooth gain: ratio of blurred sums, so it cannot imprint the detail's own column pattern as streaks
  vec3 Rs = mix(vec3(1.0), as_ / max(bs, vec3(1e-7)), step(vec3(1e-6), bs));
  Rs = min(Rs, vec3(20.0));
  if (uMode < 0.5) { gl_FragColor = vec4(Rs, textureLod(uBM, vUv, uBLod).r); return; }
  vec2 uv = vec2(mix(uExt.x, uExt.y, vUv.x), mix(uExt.z, uExt.w, vUv.y));
  float din = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
  float wi = clamp(din / 0.02, 0.0, 1.0);
  vec4 fi = wi > 0.0 ? texture(uFine, uv) : vec4(0.0);
  vec4 fs = wi < 1.0 ? texture(uSyn, vUv) : vec4(0.0);
  vec3 fr = (wi * fi.rgb + (1.0 - wi) * fs.rgb) * uInvScale; float fa = mix(fs.a, fi.a, wi);
  // what the smooth gain misses head-on, plus the fitted fine layer (seen through Tl), per unit of weight
  vec3 need = a.a * fr + (a.rgb - b.rgb * Rs);
  gl_FragColor = vec4(b.a > 1e-6 ? need / b.a : vec3(0.0), fa);
}`;

function makeVolume(meta, bytes, fineTex, synTex, occTex, detTex) {
  const M = meta.M;
  const tex = new THREE.Data3DTexture(bytes, M, M, M);
  tex.format = THREE.RGBAFormat; tex.type = THREE.UnsignedByteType;
  tex.minFilter = tex.magFilter = THREE.LinearFilter; tex.unpackAlignment = 1; tex.needsUpdate = true;
  const mat = new THREE.ShaderMaterial({
    vertexShader: "varying vec3 vWorld; void main() { vec4 w = modelMatrix * vec4(position, 1.0); vWorld = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }",
    fragmentShader: frag,
    uniforms: {
      uVol: { value: tex }, uE0: { value: meta.e0 }, uLogR: { value: Math.log1p(meta.emax / meta.e0) },
      uXmax: { value: meta.xmax }, uSteps: { value: qs.has("steps") ? +qs.get("steps") : 160 },
      uExp: { value: qs.has("exp") ? +qs.get("exp") : 1 }, uDust: { value: qs.has("dust") ? +qs.get("dust") : 1 }, uScale: { value: meta.scale },
      uFine: { value: fineTex }, uSyn: { value: synTex }, uOcc: { value: occTex }, uStep: { value: qs.has("step") ? +qs.get("step") : 0.02 }, uJitOff: { value: 0 }, uExt: { value: new THREE.Vector4(meta.U0, meta.U1, meta.V0, meta.V1) }, uDc: { value: meta.D }, uH: { value: meta.h }, uFS: { value: meta.fineSigma }, uFineOn: { value: qs.has("nofine") ? 0 : 1 },
      uDet: { value: detTex }, uDetV: { value: null }, uDetScene: { value: 0 }, uDetBox: { value: 0.875 }, uDetW: { value: null }, uDetMix: { value: 0 }, uN1: { value: null }, uN2: { value: null }, uMode: { value: 0 },
      uDF: { value: null }, uBM: { value: null }, uBScale: { value: qs.has("bscale") ? +qs.get("bscale") : 0.6 }, uBZ: { value: qs.has("bz") ? +qs.get("bz") : 0.14 },
      uBOn: { value: qs.has("nobands") ? 0 : 1 }, uBAlb: { value: qs.has("balb") ? +qs.get("balb") : 1.5 }, uBOff: { value: qs.has("boff") ? +qs.get("boff") : -0.12 },
      uBK: { value: 9 * (qs.has("bstr") ? +qs.get("bstr") : 1) }, uBBase: { value: qs.has("bbase") ? +qs.get("bbase") : 0.3 }, uBLod: { value: qs.has("blod") ? +qs.get("blod") : 5 }, uBNorm: { value: qs.has("nobnorm") ? 0 : 1 }, uBNMin: { value: qs.has("bnmin") ? +qs.get("bnmin") : 0.25 }, uBNMax: { value: qs.has("bnmax") ? +qs.get("bnmax") : 2.5 }, uDetOn: { value: qs.has("nodet") ? 0 : 1 }, uDetScale: { value: qs.has("dscale") ? +qs.get("dscale") : 1.0 },
      uDetAmp: { value: qs.has("damp") ? +qs.get("damp") : 1.0 }, uDetK: { value: qs.has("dk") ? +qs.get("dk") : 0.7 },
      uLanes: { value: null }, uLK: { value: qs.has("nolanes") ? 0 : (qs.has("lstr") ? +qs.get("lstr") : 2.5) }, uLAlb: { value: qs.has("lalb") ? +qs.get("lalb") : 1.0 }, uLOff: { value: qs.has("loff") ? +qs.get("loff") : -0.04 }, uLThk: { value: qs.has("lthk") ? +qs.get("lthk") : 2 },
      uFZ: { value: qs.has("fz") ? +qs.get("fz") : 0.04 }, uFQ: { value: qs.has("fq") ? +qs.get("fq") : 1.0 }, uFMin: { value: qs.has("fmin") ? +qs.get("fmin") : 0.3 },
    },
    side: THREE.BackSide, transparent: true, depthTest: false, depthWrite: false,
    blending: THREE.NoBlending,          // output is already premultiplied; it is the only thing in its buffer
  });
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2), mat);
  mesh.frustumCulled = false;
  // ray march at reduced resolution, then scale up (the volume is soft anyway). While the view moves, the gas
  // is drawn at a lower resolution that adapts to keep the frame rate up; once the view rests, the full-quality
  // image is filled in strip by strip over a few frames (so a new drag is never blocked) and then swapped in
  const VRES = qs.has("vres") ? +qs.get("vres") : 0.5;           // moving frames: this fraction of the screen, times the adaptive scale
  const RRES = qs.has("rres") ? +qs.get("rres") : 1.0;           // the still image: full screen resolution
  const vs = new THREE.Scene(); vs.add(mesh);
  const mkRT = () => { const t = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: false }); t.texture.minFilter = t.texture.magFilter = THREE.LinearFilter; return t; };
  const rt = mkRT(), rtLow = mkRT();
  // at rest, NACC passes with evenly spread ray offsets are summed (half float) and averaged: no banding, no grain
  const NACC = qs.has("acc") ? Math.max(1, +qs.get("acc")) : 4;
  const mkF = () => { const t = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: false, type: THREE.HalfFloatType }); t.texture.minFilter = t.texture.magFilter = THREE.LinearFilter; return t; };
  const rtTmp = mkRT(), rtAcc = mkF();
  const qv = "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }";
  const addMat = new THREE.ShaderMaterial({ vertexShader: qv, fragmentShader: "uniform sampler2D uTex; varying vec2 vUv; void main() { gl_FragColor = texture2D(uTex, vUv); }",
    uniforms: { uTex: { value: rtTmp.texture } }, depthTest: false, depthWrite: false, transparent: true,
    blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneFactor });
  const avgMat = new THREE.ShaderMaterial({ vertexShader: qv, fragmentShader: "uniform sampler2D uTex; uniform float uInv; varying vec2 vUv; void main() { gl_FragColor = texture2D(uTex, vUv) * uInv; }",
    uniforms: { uTex: { value: rtAcc.texture }, uInv: { value: 1 } }, depthTest: false, depthWrite: false, blending: THREE.NoBlending });
  const pScene = new THREE.Scene(), pQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), addMat); pQuad.frustumCulled = false; pScene.add(pQuad);
  const pCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const blit = (r, material, target, clear) => {
    const prev = r.getRenderTarget(); pQuad.material = material; r.setRenderTarget(target);
    if (clear) { r.setClearColor(0x000000, 0); r.clear(); }
    const ac = r.autoClear; r.autoClear = false;          // the sum must survive each added pass
    r.render(pScene, pCam); r.autoClear = ac; r.setRenderTarget(prev); r.setClearColor(0x000000, 1);
  };
  // one pass k of NACC (or of the whole frame when y0..y1 covers it) into the sum
  const accPass = (r, cam, k, w, h, y0, y1) => {
    mat.uniforms.uJitOff.value = (k + 0.5) / NACC;
    for (const t of [rtTmp, rtAcc]) { t.scissor.set(0, y0, w, y1 - y0); t.scissorTest = true; }
    marchInto(r, cam, rtTmp, 1);
    blit(r, addMat, rtAcc, k === 0);
    for (const t of [rtTmp, rtAcc]) t.scissorTest = false;
    mat.uniforms.uJitOff.value = 0;
  };
  const showAvg = (r, n) => { avgMat.uniforms.uInv.value = 1 / n; blit(r, avgMat, rt, false); };
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
    vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
    fragmentShader: "uniform sampler2D uTex; varying vec2 vUv; void main() { gl_FragColor = texture2D(uTex, vUv); }",
    uniforms: { uTex: { value: rt.texture } }, depthTest: false, depthWrite: false, transparent: true,
    blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
  }));
  quad.frustumCulled = false; quad.renderOrder = 1;
  const sz = new THREE.Vector2(); let lastKey = "", strip = -1, nStrips = 1, lastChange = 0, pass = 0, lastCam = null;
  const P = PERF;
  const marchInto = (r, cam, target, stepMul) => {
    const prev = r.getRenderTarget(), s = mat.uniforms.uStep.value;
    mat.uniforms.uStep.value = s * stepMul;
    r.setRenderTarget(target); r.setClearColor(0x000000, 0); r.clear(); r.render(vs, cam);
    r.setRenderTarget(prev); r.setClearColor(0x000000, 1); mat.uniforms.uStep.value = s;
  };
  quad.onBeforeRender = (r, _s, cam) => {
    r.getDrawingBufferSize(sz);
    const w = Math.max(1, Math.round(sz.x * RRES)), h = Math.max(1, Math.round(sz.y * RRES));
    const wm = Math.max(1, Math.round(sz.x * VRES)), hm = Math.max(1, Math.round(sz.y * VRES));
    if (rt.width !== w || rt.height !== h) { for (const t of [rt, rtTmp, rtAcc]) t.setSize(w, h); lastKey = ""; lastCam = null; }
    // the orbit eases out for seconds with sub-pixel drift: camera changes below ~1/4 pixel count as resting
    const u = mat.uniforms, ce = cam.matrixWorld.elements, pe = cam.projectionMatrix.elements;
    let moved = !lastCam;
    if (lastCam) { const tol = 0.25 * 2 * Math.tan(THREE.MathUtils.degToRad(cam.fov / 2)) / h;
      for (let i = 0; i < 16 && !moved; i++) if (Math.abs(ce[i] - lastCam[i]) > tol * (i >= 12 ? cam.position.length() : 1) || pe[i] !== lastCam[16 + i]) moved = true; }
    if (moved) lastCam = [...ce, ...pe];
    const key = (moved ? "m" + performance.now() : "") + [u.uExp.value, u.uDust.value, u.uFineOn.value, u.uDetOn.value, u.uDetAmp.value].join(",");
    if (quad.userData.normDirty) { quad.userData.normDirty = false; updateNorm(r); }
    const changed = key !== lastKey || window.__force, now = performance.now();
    lastKey = key; window.__force = false;
    if (P.mode === "full") {                    // always full quality (the earlier behaviour)
      if (changed) { for (let k = 0; k < NACC; k++) accPass(r, cam, k, w, h, 0, h); showAvg(r, NACC); P.lastMs = 0; }
      quad.material.uniforms.uTex.value = rt.texture; P.state = "full"; return;
    }
    if (changed) {
      // moving: low resolution (adaptive) and a coarser ray step; full image redone once the view rests
      const lw = Math.max(1, Math.round(wm * P.scale)), lh = Math.max(1, Math.round(hm * P.scale));
      if (rtLow.width !== lw || rtLow.height !== lh) rtLow.setSize(lw, lh);
      marchInto(r, cam, rtLow, P.motionStep);
      quad.material.uniforms.uTex.value = rtLow.texture;
      strip = -1; pass = 0; lastChange = now; P.state = "moving"; P.drew = true; return;
    }
    if (P.mode === "fast") return;
    if (strip < 0 && now - lastChange > P.restMs && quad.material.uniforms.uTex.value !== rt.texture) {
      // estimated cost of a full frame from the measured moving frame time; split so each strip fits a frame
      const est = P.frameMs * P.motionStep / (P.scale * P.scale) * (RRES / VRES) ** 2;
      nStrips = Math.max(1, Math.min(32, Math.ceil(est / P.stripMs))); strip = 0; pass = 0; P.state = "refining";
    }
    if (strip >= 0) {
      const y0 = Math.floor(h * strip / nStrips), y1 = Math.floor(h * (strip + 1) / nStrips);
      accPass(r, cam, pass, w, h, y0, y1);
      if (++strip >= nStrips) {         // a pass is complete: show the average so far, then start the next one
        showAvg(r, pass + 1); quad.material.uniforms.uTex.value = rt.texture;
        if (++pass >= NACC) { strip = -1; P.state = "sharp"; } else strip = 0;
      }
    }
  };
  // per-photo-pixel brightness correction for the detail, computed on the GPU along head-on rays
  const NW = qs.has("nres") ? +qs.get("nres") : 1024, NH = Math.round(NW * (meta.V1 - meta.V0) / (meta.U1 - meta.U0));
  const mk = (mip, f = 1) => {
    const t = new THREE.WebGLRenderTarget(NW * f, NH * f, { depthBuffer: false, type: THREE.HalfFloatType, generateMipmaps: mip,
      minFilter: mip ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter, magFilter: THREE.LinearFilter });
    return t;
  };
  const rA = mk(true), rB = mk(true), rBL = mk(false), rN1 = mk(false), rN2 = mk(false), rBM = mk(true);
  const nmat = new THREE.ShaderMaterial({
    defines: { NORM: 1 },
    vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
    fragmentShader: frag, uniforms: mat.uniforms, depthTest: false, depthWrite: false, blending: THREE.NoBlending,
  });
  const cmat = new THREE.ShaderMaterial({
    vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
    fragmentShader: combFrag, depthTest: false, depthWrite: false, blending: THREE.NoBlending,
    uniforms: { uA: { value: rA.texture }, uB: { value: rB.texture }, uBL: { value: rBL.texture }, uFine: { value: fineTex }, uSyn: { value: synTex },
      uLod: { value: qs.has("nlod") ? +qs.get("nlod") : 4.5 }, uMode: { value: 0 }, uH: { value: meta.h }, uExt: mat.uniforms.uExt, uInvScale: { value: 1 / meta.scale }, uBM: { value: null }, uBLod: mat.uniforms.uBLod },
  });
  const bmat = new THREE.ShaderMaterial({
    vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
    fragmentShader: dustFrag, depthTest: false, depthWrite: false, blending: THREE.NoBlending,
    uniforms: { uA: { value: rA.texture }, uFine: { value: fineTex }, uSyn: { value: synTex }, uExt: mat.uniforms.uExt,
      uInvScale: { value: 1 / meta.scale }, uBOff: mat.uniforms.uBOff, uDF: mat.uniforms.uDF, uBScale: mat.uniforms.uBScale, uBZ: mat.uniforms.uBZ, uDc: { value: meta.D }, uH: { value: meta.h },
      uBA: { value: qs.has("ba") ? +qs.get("ba") : 0.12 }, uBThr: { value: qs.has("bthr") ? +qs.get("bthr") : 0.04 } },
  });
  mat.uniforms.uBM.value = rBM.texture; cmat.uniforms.uBM.value = rBM.texture; mat.userData = { bmat };
  const nquad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), nmat); nquad.frustumCulled = false;
  const ns = new THREE.Scene(); ns.add(nquad); const ncam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const updateNorm = (r) => {
    const prev = r.getRenderTarget();
    nquad.material = nmat;
    mat.uniforms.uMode.value = 0; r.setRenderTarget(rA); r.render(ns, ncam);
    nquad.material = bmat; r.setRenderTarget(rBM); r.render(ns, ncam);
    // the photo's lanes sit at about the fitted depth: their head-on darkening is made up for only by the fine layer
    // there (not by the smooth gain, which spreads through the whole depth and showed as streaks when tilted)
    nquad.material = nmat; mat.uniforms.uMode.value = 1;
    const lk = mat.uniforms.uLK.value, sep = !qs.has("lanegain");
    if (sep) mat.uniforms.uLK.value = 0;
    r.setRenderTarget(rB); r.render(ns, ncam);
    mat.uniforms.uLK.value = lk;
    if (sep) { r.setRenderTarget(rBL); r.render(ns, ncam); }
    cmat.uniforms.uBL.value = sep ? rBL.texture : rB.texture;
    nquad.material = cmat;
    for (const [m, t] of [[0, rN1], [1, rN2]]) { cmat.uniforms.uMode.value = m; r.setRenderTarget(t); r.render(ns, ncam); }
    r.setRenderTarget(prev); mat.uniforms.uMode.value = 0;
    mat.uniforms.uN1.value = rN1.texture; mat.uniforms.uN2.value = rN2.texture; window.__force = true;
  };
  quad.userData.updateNorm = updateNorm; quad.userData.normDirty = true;
  quad.userData.dispose = () => { rt.dispose(); rtLow.dispose(); for (const t of [rA, rB, rBL, rN1, rN2, rBM]) t.dispose(); nmat.dispose(); cmat.dispose(); bmat.dispose(); nquad.geometry.dispose(); mesh.geometry.dispose(); };
  return { quad, mat };
}

function makeStars(meta, cat, volMat, vol) {
  const r = (() => { let s = 11; return () => ((s = (s * 16807) % 2147483647) / 2147483647); })();
  const Dh = meta.D, h = meta.h;
  const inFrame = (x, y, z) => { const p = Dh / (Dh - z); const u = x * p + 0.5, v = y * p / h + 0.5; return z < Dh && u > 0 && u < 1 && v > 0 && v < 1; };
  const pos = [], col = [], size = [], isCat = [];
  let catFlag = 1;
  const add = (x, y, z, sz, c, b) => { pos.push(x, y, z); col.push(c[0] * b, c[1] * b, c[2] * b); size.push(sz); isCat.push(catFlag); };
  // real stars from the photo, at the depths the earlier pipeline estimated
  for (const st of cat.stars) {
    const z = st.z, p = (Dh - z) / Dh;
    add((st.x - 0.5) * p, (h / 2 - st.y) * p, z, 0.35 + 0.15 * Math.sqrt(st.a), st.c, Math.min(1, 0.03 + st.f * 0.06));
  }
  catFlag = 0;
  // simulated young cluster and field stars, only where the photo does not already show stars
  const S = meta.S, gauss = () => Math.sqrt(-2 * Math.log(r() + 1e-9)) * Math.cos(2 * Math.PI * r());
  for (let i = 0; i < 1400; i++) {
    const s = 0.3 * Math.abs(1 + 0.6 * gauss());
    const x = S[0] + gauss() * s, y = S[1] + gauss() * s, z = S[2] + gauss() * s * 0.8;
    if (!inFrame(x, y, z)) add(x, y, z, 0.5 + 1.2 * Math.pow(r(), 6), [1, 0.85 + 0.15 * r(), 0.7 + 0.3 * r()], 0.5 + 0.5 * r());
  }
  for (let i = 0; i < 3000; i++) {
    const R = 4 + 6 * r(), th = Math.acos(2 * r() - 1), ph = 2 * Math.PI * r();
    const x = R * Math.sin(th) * Math.cos(ph), y = R * Math.sin(th) * Math.sin(ph), z = R * Math.cos(th);
    if (!inFrame(x, y, z)) add(x, y, z, 0.4 + 0.8 * Math.pow(r(), 8), [0.9 + 0.1 * r(), 0.9, 0.85 + 0.15 * r()], 0.6 + 0.4 * r());
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
  g.setAttribute("size", new THREE.Float32BufferAttribute(size, 1));
  g.setAttribute("cat", new THREE.Float32BufferAttribute(isCat, 1));
  // dust between each photo star and the head-on camera never changes: work it out once here
  const M = meta.M, tauH = new Float32Array(isCat.length);
  const extAt = (x, y, z) => {
    if (Math.abs(x) >= 1 || Math.abs(y) >= 1 || Math.abs(z) >= 1) return 0;
    const i = Math.min(M - 1, (x + 1) / 2 * M | 0), j = Math.min(M - 1, (y + 1) / 2 * M | 0), k = Math.min(M - 1, (z + 1) / 2 * M | 0);
    const a = vol[((k * M + j) * M + i) * 4 + 3] / 255; return a * a * meta.xmax;
  };
  for (let n = 0; n < isCat.length; n++) {
    if (!isCat[n]) continue;
    const x = pos[3 * n], y = pos[3 * n + 1], z = pos[3 * n + 2], dx = -x, dy = -y, dz = meta.D - z;
    const tEnd = Math.min(1, (1 - z) / dz), steps = 48, dt = tEnd / steps, L = Math.hypot(dx, dy, dz);
    let tau = 0;
    for (let q = 0; q < steps; q++) { const t = (q + 0.5) * dt; tau += extAt(x + dx * t, y + dy * t, z + dz * t); }
    tauH[n] = tau * dt * L;
  }
  g.setAttribute("tauHome", new THREE.Float32BufferAttribute(tauH, 1));
  const m = new THREE.ShaderMaterial({
    vertexShader: /* glsl */`
      precision highp sampler3D;
      attribute float size; attribute vec3 color; attribute float cat; attribute float tauHome;
      uniform sampler3D uVol; uniform float uPx, uXmax, uDust, uDc;
      varying vec3 vC; varying float vB;
      // dust optical depth along the segment a -> b, inside the volume box only
      float tauSeg(vec3 a, vec3 b) {
        vec3 d = b - a; float len = length(d); if (len < 1e-5) return 0.0; d /= len;
        vec3 inv = 1.0 / d, ta = (vec3(-1.0) - a) * inv, tb = (vec3(1.0) - a) * inv;
        vec3 tmn = min(ta, tb), tmx = max(ta, tb);
        float t0 = max(max(tmn.x, tmn.y), max(tmn.z, 0.0)), t1 = min(min(min(tmx.x, tmx.y), tmx.z), len);
        if (t1 <= t0) return 0.0;
        float dt = (t1 - t0) / 24.0, tau = 0.0;
        for (int i = 0; i < 24; i++) { float al = texture(uVol, (a + d * (t0 + (float(i) + 0.5) * dt)) * 0.5 + 0.5).a; tau += al * al * uXmax * uDust * dt; }
        return tau;
      }
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * mv;
        float s = size * uPx * 1.7 * (4.6 / max(0.3, -mv.z)); gl_PointSize = max(2.0, s * 3.0);
        float Tv = exp(-tauSeg(position, cameraPosition));
        // photo stars already show the dust in front of them head-on: only the change counts
        float att = cat > 0.5 ? min(3.0, Tv / max(0.05, exp(-tauHome * uDust))) : Tv;
        vB = min(1.0, s / 1.2) * att; vC = color;
      }`,
    fragmentShader: "varying vec3 vC; varying float vB; void main(){ vec2 q = gl_PointCoord - 0.5; float a = exp(-dot(q,q) * 40.0); gl_FragColor = vec4(vC * a * vB, 1.0); }",
    uniforms: { uPx: { value: 1 }, uVol: volMat.uniforms.uVol, uXmax: volMat.uniforms.uXmax, uDust: volMat.uniforms.uDust, uDc: { value: meta.D } }, transparent: true, depthTest: false, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  const pts = new THREE.Points(g, m);
  pts.renderOrder = 100; pts.frustumCulled = false;
  const tmp = new THREE.Vector2();
  // sizes were set for the FOV lens; a longer lens enlarges the stars along with the gas
  pts.onBeforeRender = (rr, _s, cam) => { rr.getDrawingBufferSize(tmp); m.uniforms.uPx.value = tmp.y / 900 * Math.tan(FOV * Math.PI / 360) / Math.tan(cam.fov * Math.PI / 360); };
  return pts;
}

function makeFrame(h) {
  // where the photo crop would sit: x in [-0.5, 0.5], aspect of the crop
  const pts = [[-0.5, -h / 2], [0.5, -h / 2], [0.5, h / 2], [-0.5, h / 2], [-0.5, -h / 2]].map(([x, y]) => new THREE.Vector3(x, y, 0));
  const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineDashedMaterial({ color: 0x6688aa, dashSize: 0.04, gapSize: 0.03, transparent: true, opacity: 0.6, depthTest: false }));
  line.computeLineDistances(); line.renderOrder = 101;
  return line;
}

let gpuName = "";
function showPerf() {
  const el = $("perf"); if (!el) return;
  if (!gpuName) { const gl = renderer.getContext(), ext = gl.getExtension("WEBGL_debug_renderer_info");
    gpuName = (ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER)) || "unknown"; }
  const st = PERF.mode === "full" ? "full quality" : PERF.state === "moving" ? Math.round(PERF.scale * 100) + "% resolution while moving"
    : PERF.state === "refining" ? "sharpening…" : "full quality";
  el.textContent = PERF.fps.toFixed(0) + " fps · " + st + " · GPU: " + gpuName.replace(/^ANGLE \((.*)\)$/, "$1");
}
function fail(e) { $("status").textContent = "Could not load: " + e.message; console.error(e); }
const MW_CREDIT = "Star and cloud positions in depth are modelled, not observed. Photo: NASA, STScI, Caltech/IPAC (Roman); processing A. Pagan, J. DePasquale, D. Fadda (STScI), R. Hurt (Caltech/IPAC), M. Rizzo (NASA-GSFC).";
const SCENES = {
  orion: { sceneDetail: true, photoH: 1.1445, gal: [209.0, -19.4], title: "Simulated Orion Nebula, fitted to the photo",
    blurb: "Turbulent blister cloud lit by the Trapezium stars, fitted to the Roman photo inside the dashed frame and simulated beyond it.",
    credit: "Simulated, not observed. Geometry after published Orion models (Trapezium in front of a carved molecular cloud, the Bar, the Veil). Photo: NASA, STScI, Caltech/IPAC (Roman); processing J. DePasquale, A. Pagan, D. Fadda (STScI), R. Hurt (Caltech/IPAC), M. Rizzo (NASA-GSFC). Background sky: NASA/Goddard Space Flight Center Scientific Visualization Studio (Deep Star Maps 2020); Gaia DR2: ESA/Gaia/DPAC." },
  carina: { sceneDetail: true, photoH: 0.7113, gal: [287.6, -0.6], title: "Simulated Carina Nebula, fitted to the photo",
    blurb: "A blown-out bubble lit by the Trumpler 14/16 clusters, with a second cavity around the lower-right cluster, fitted to the Roman photo inside the dashed frame and simulated beyond it.",
    credit: "Simulated, not observed. Geometry is a simplified model of Carina's central bubble. Photo: NASA, STScI, Caltech/IPAC (Roman); processing J. DePasquale, A. Pagan, D. Fadda (STScI), R. Hurt (Caltech/IPAC), M. Rizzo (NASA-GSFC). Background sky: NASA/Goddard Space Flight Center Scientific Visualization Studio (Deep Star Maps 2020); Gaia DR2: ESA/Gaia/DPAC." },
  // measured 3D positions instead of a simulation (crab.js); shares the Milky Way scenes' lens and drawing loop
  crab: { milkyWay: true, kind: "crab", title: "Crab Nebula, from measured 3D positions",
    blurb: "The wreck of a star seen to explode in 1054. Its filaments sit at depths measured from how fast each one moves toward or away from us, coloured by Hubble's photo. The blue-white inner glow is modelled, with a tilted disc around the pulsar at the centre. Turn it to see the hollow, honeycombed shell.",
    credit: "Filament positions: measured, T. Martin, D. Milisavljevic and L. Drissen (2021), SITELLE at CFHT, at a distance of 6,500 light-years. Where nothing was measured, depths are filled in from nearby gas. Inner glow and star distances are modelled. Photo: NASA, ESA, STScI, W. Blair (JHU); processing J. DePasquale (STScI)." },
  // Webb's photo spread through a published 3D shape, refitted to the photo (sim/ngc1514); drawn by crab.js too
  ngc1514: { milkyWay: true, kind: "crab", title: "NGC 1514, the Crystal Ball Nebula",
    blurb: "Gas and dust thrown off by a dying star, seen in infrared light by Webb. Two dusty rings sit at the ends of a tilted barrel around the star, with the lower-left ring nearer to us. Inside are a bumpy shell with two lobes and loose clouds. Turn it to see the rings open up.",
    credit: "The rings' size and tilt are fitted to the photo and agree with M. Ressler et al. (2025). The inner shell and lobes follow A. Aller et al. (2021). The wall between the rings, the clouds' depths and the star distances are modelled, not measured. Photo: NASA, ESA, CSA, STScI, M. Ressler (NASA-JPL), D. Jones (IAC); processing A. Pagan (STScI)." },
  // Milky Way scenes (milkyway.js): stars and dust clouds instead of a gas simulation
  mw_core: { milkyWay: true, title: "Milky Way: galactic centre", blurb: "The glowing heart of the galaxy, with dust streaming off it. Clouds with published distances are in their real order; other depths, and the patches in the glow, are guesses.", credit: MW_CREDIT },
  mw_wide: { milkyWay: true, title: "Milky Way: wide view", blurb: "The galactic centre and the branching clouds together, with the chain of dark clouds between them. Clouds with published distances are in their real order; other depths, and the patches in the glow, are guesses.", credit: MW_CREDIT },
  mw_tree: { milkyWay: true, title: "Milky Way: branching dust clouds", blurb: "Dark, tree-like clouds south of the galactic centre. Clouds with published distances are in their real order; other depths, and the patches in the glow, are guesses.", credit: MW_CREDIT },
};
const mwKind = () => SCENES[sceneName].kind || "mw", mwMade = {};   // one renderer per kind, made on first use
let mw = null, mwOn = false;                      // the Milky Way renderer, made on first use; mwOn while one of its scenes shows
const isMW = () => !!SCENES[sceneName].milkyWay;
const homeDist = () => isMW() ? MW_HOME : D;
// the lens that just fits the whole photo on the screen from the home view. The photo only lines up from its own
// viewpoint, so a scene is brought closer with the lens, not by moving the camera. photoH: photo height, width = 1
const photoFov = (aspect) => isMW() ? mwFov(aspect) : (2 * Math.atan(1.06 * Math.max(SCENES[sceneName].photoH / 2, 0.5 / aspect) / D) * 180) / Math.PI;
let lens = "nebula";
function setLens() {
  const kind = isMW() ? mwKind() : "nebula", r = homeDist(), far = kind !== "nebula";
  camera.fov = photoFov(camera.aspect); camera.updateProjectionMatrix();
  if (kind === lens) return; lens = kind;
  camera.near = far ? 0.05 : 0.01; camera.updateProjectionMatrix();
  controls.minDistance = far ? 0.9 : 1.2; controls.maxDistance = 9;
  const o = camera.position.clone().sub(controls.target).normalize(); controls.target.set(0, 0, 0);
  if (!qs.has("dist")) camera.position.copy(o.multiplyScalar(r)); camera.lookAt(0, 0, 0);
  for (const e of document.querySelectorAll("[data-for]")) e.hidden = !e.dataset.for.split(" ").includes(kind);
}
let cur = null, loadToken = 0; const detPromises = {};
// scale 2: finer detail (2.35x more tiles) reads much sharper from the side than the earlier 0.85
// only the whole-scene detail trained on side views (sim/scene_train.py) is left; the older tiled styles were dropped
const DETAIL = { scene: { scene: true } };
const DEFAULT_DETAIL = "scene";
// scenes with whole-scene trained detail (scene_train.py, overnight on a GPU) use it by default
const sceneDefault = (n) => SCENES[n].sceneDetail ? "scene" : DEFAULT_DETAIL;
const hasSceneDetail = (n) => !!(SCENES[n].sceneDetail || SCENES[n].sceneDetailOpt);   // trained whole-scene detail available (default or option)
const styleFor = (style, n) => !DETAIL[style] ? sceneDefault(n) : (DETAIL[style].scene && !hasSceneDetail(n)) ? DEFAULT_DETAIL : style;
let userStyle = null;   // a style picked by hand (or ?dstyle=) is kept across scenes where it exists   // per-region detail, further trained on side views of each nebula (sim/side_train.py, GPU)
const DEFAULT_SCENE = "ngc1514";
let sceneName = DEFAULT_SCENE;
// shared small-scale 3D detail (log-encoded 8-bit atlas, 16 slices per row), tiled across the volume
function loadDetail(style) { return DETAIL[style].scene ? loadSceneDetail(sceneName).then((d) => d.fine) : loadTex3D(DETAIL[style].file.replace("{scene}", sceneName), DETAIL[style].mix ? 4 : 1); }
// whole-scene detail (scene_train.py): one R^3 volume over |p| < box, stored as several 8-bit atlas PNGs, plus a fine tiled grain
function loadSceneDetail(name) {
  const key = "scene:" + name;
  if (!detPromises[key]) detPromises[key] = (async () => {
    const info = await fetch("./data/" + name + "/detail_scene.json").then((r) => r.json()), R = info.res, a = new Uint8Array(R * R * R);
    await Promise.all(info.files.map(async (f, k) => {
      const img = new Image(); img.src = "./data/" + name + "/" + f; await img.decode();
      const c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
      const g = c.getContext("2d", { willReadFrequently: true }); g.drawImage(img, 0, 0);
      const d = g.getImageData(0, 0, img.width, img.height).data, nz = Math.min(info.slicesPerFile, R - k * info.slicesPerFile);
      for (let z = 0; z < nz; z++) { const r0 = Math.floor(z / info.cols) * R, c0 = (z % info.cols) * R, zo = (k * info.slicesPerFile + z) * R * R;
        for (let y = 0; y < R; y++) { const ro = ((r0 + y) * img.width + c0) * 4, o = zo + y * R; for (let x = 0; x < R; x++) a[o + x] = d[ro + x * 4]; } }
    }));
    const t = new THREE.Data3DTexture(a, R, R, R);
    t.format = THREE.RedFormat; t.minFilter = t.magFilter = THREE.LinearFilter; t.wrapS = t.wrapT = t.wrapR = THREE.ClampToEdgeWrapping; t.unpackAlignment = 1; t.needsUpdate = true;
    const fine = await loadTex3D(name + "/" + info.fine, 1);
    return { vol: t, fine, box: info.box, scale: info.fineScale };
  })();
  return detPromises[key];
}
async function applyDetail(mat, style) {
  const u = mat.uniforms, sd = DETAIL[style].scene ? await loadSceneDetail(sceneName) : null;
  u.uDetScene.value = sd ? 1 : 0; u.uDetV.value = sd ? sd.vol : null; if (sd) u.uDetBox.value = sd.box;
  u.uDetMix.value = DETAIL[style].mix ? 1 : 0; if (!qs.has("dscale")) u.uDetScale.value = sd ? sd.scale : DETAIL[style].scale;
}
function loadTex3D(file, nc = 1) {
  if (!detPromises[file]) detPromises[file] = (async () => {
    const img = new Image(); img.src = "./data/" + file; await img.decode();
    const c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
    const g = c.getContext("2d", { willReadFrequently: true }); g.drawImage(img, 0, 0);
    const d = g.getImageData(0, 0, img.width, img.height).data, N = img.width / 16, a = new Uint8Array(N * N * N * nc);
    for (let z = 0; z < N; z++) { const r0 = Math.floor(z / 16) * N, c0 = (z % 16) * N;
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) for (let ch = 0; ch < nc; ch++) a[((z * N + y) * N + x) * nc + ch] = d[((r0 + y) * img.width + c0 + x) * 4 + ch]; }
    const t = new THREE.Data3DTexture(a, N, N, N);
    t.format = nc === 4 ? THREE.RGBAFormat : THREE.RedFormat; t.minFilter = t.magFilter = THREE.LinearFilter;
    t.wrapS = t.wrapT = t.wrapR = THREE.RepeatWrapping; t.unpackAlignment = 1; t.needsUpdate = true;
    return t;
  })();
  return detPromises[file];
}
async function setDetailStyle(style) {
  style = styleFor(style, sceneName);
  $("detStyle").value = style;
  const t = await loadDetail(style);
  if (!cur) return;
  cur.mat.uniforms.uDet.value = t; await applyDetail(cur.mat, style);
  cur.quad.userData.normDirty = true; window.__force = true;
}

// background sky: NASA/GSFC SVS Deep Star Maps 2020 (galactic, 8k), turned so that the nebula sits at its real
// galactic longitude and latitude behind the head-on view, galactic north up
const sky = new THREE.Group(); sky.renderOrder = -10; sky.visible = false; scene.add(sky);
const skyU = { uTex: { value: null }, uG: { value: new THREE.Matrix3() }, uBright: { value: qs.has("skyb") ? +qs.get("skyb") : 0.6 } };
(function makeSky() {
  const tex = new THREE.TextureLoader().load("./data/sky_nasa.jpg"); tex.colorSpace = THREE.NoColorSpace; tex.wrapS = THREE.RepeatWrapping;
  tex.minFilter = THREE.LinearMipmapLinearFilter; tex.anisotropy = 4; skyU.uTex.value = tex;
  const glow = new THREE.Mesh(new THREE.SphereGeometry(50, 64, 32), new THREE.ShaderMaterial({
    uniforms: skyU, side: THREE.BackSide, depthTest: false, depthWrite: false,
    vertexShader: "varying vec3 vD; void main() { vD = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
    fragmentShader: `uniform sampler2D uTex; uniform mat3 uG; uniform float uBright; varying vec3 vD;
      void main() { vec3 g = normalize(uG * normalize(vD)); float l = atan(g.y, g.x), b = asin(clamp(g.z, -1.0, 1.0));
        vec2 uv = vec2(0.5 - l / 6.2831853, 0.5 + b / 3.1415927);   // l = 0 in the middle, increasing to the left
        vec2 dx = dFdx(uv), dy = dFdy(uv); dx.x -= floor(dx.x + 0.5); dy.x -= floor(dy.x + 0.5);   // no mip seam at the wrap
        gl_FragColor = vec4(textureGrad(uTex, vec2(fract(uv.x), uv.y), dx, dy).rgb * uBright, 1.0); }`,
  }));
  glow.renderOrder = -10; glow.frustumCulled = false; sky.add(glow);
})();
function orientSky(name) {
  const [l0, b0] = SCENES[name].gal.map((x) => x * Math.PI / 180);
  const f = new THREE.Vector3(Math.cos(b0) * Math.cos(l0), Math.cos(b0) * Math.sin(l0), Math.sin(b0));   // toward the nebula
  const u = new THREE.Vector3(0, 0, 1).addScaledVector(f, -f.z).normalize(), r = new THREE.Vector3().crossVectors(f, u);
  // world = (r, u, -f) . galactic; the shader needs galactic = M . world
  skyU.uG.value.set(r.x, u.x, -f.x, r.y, u.y, -f.y, r.z, u.z, -f.z);
}

async function buildScene(name, token) {
  const base = "./data/" + name + "/";
  const [meta, cat] = await Promise.all([fetch(base + "meta.json").then((r) => r.json()), fetch(base + "stars.json").then((r) => r.json())]);
  const pixels = async (url) => {
    const img = new Image(); img.src = url; await img.decode();
    const c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
    const g = c.getContext("2d", { willReadFrequently: true }); g.drawImage(img, 0, 0);
    return { w: img.width, d: g.getImageData(0, 0, img.width, img.height).data };
  };
  const [pe, px] = await Promise.all([pixels(base + "vol_e.png"), pixels(base + "vol_x.png")]);
  const M = meta.M, cols = 16, vol = new Uint8Array(M * M * M * 4);
  for (let z = 0; z < M; z++) {
    const r0 = Math.floor(z / cols) * M, c0 = (z % cols) * M;
    for (let y = 0; y < M; y++) for (let x = 0; x < M; x++) {
      const s = ((r0 + y) * pe.w + c0 + x) * 4, o = ((z * M + y) * M + x) * 4;
      vol[o] = pe.d[s]; vol[o + 1] = pe.d[s + 1]; vol[o + 2] = pe.d[s + 2]; vol[o + 3] = px.d[s];
    }
  }
  const [pf, pz] = await Promise.all([pixels(base + "fine.png"), pixels(base + "finez.png")]);
  const PW = meta.PW, PH = meta.PH, fineA = new Uint16Array(PW * PH * 4);
  const half = THREE.DataUtils.toHalfFloat;
  for (let j = 0; j < PH; j++) for (let i = 0; i < PW; i++) {
    const s = (j * PW + i) * 4, o = ((PH - 1 - j) * PW + i);
    for (let ch = 0; ch < 3; ch++) fineA[o * 4 + ch] = half((pf.d[s + ch] - 127.5) / 127.5 * meta.fmax);
    fineA[o * 4 + 3] = half(((pz.d[s] * 256 + pz.d[s + 1]) / 65535) * 2 - 1);
  }
  const fineTex = new THREE.DataTexture(fineA, PW, PH, THREE.RGBAFormat, THREE.HalfFloatType);
  fineTex.minFilter = fineTex.magFilter = THREE.LinearFilter; fineTex.needsUpdate = true;
  const [ps, psz] = await Promise.all([pixels(base + "synth.png"), pixels(base + "synthz.png")]);
  // invented detail: colour at synth resolution, depth (a coarser grid) resampled into alpha
  const zw = psz.w, zh = psz.d.length / 4 / zw;
  const zAt = (x, y) => { const s = ((zh - 1 - y) * zw + x) * 4; return (psz.d[s] * 256 + psz.d[s + 1]) / 65535 * 2 - 1; };   // y = 0 at the bottom
  const sw = ps.w, sh = ps.d.length / 4 / sw, synA = new Uint16Array(sw * sh * 4);
  for (let j = 0; j < sh; j++) for (let i = 0; i < sw; i++) {
    const s = (j * sw + i) * 4, yb = sh - 1 - j, o = (yb * sw + i) * 4;
    for (let ch = 0; ch < 3; ch++) synA[o + ch] = half((ps.d[s + ch] - 127.5) / 127.5 * meta.smax);
    const fx = Math.min(zw - 1.001, Math.max(0, (i + 0.5) / sw * zw - 0.5)), fy = Math.min(zh - 1.001, Math.max(0, (yb + 0.5) / sh * zh - 0.5));
    const x0 = Math.floor(fx), y0 = Math.floor(fy), ax = fx - x0, ay = fy - y0;
    synA[o + 3] = half((zAt(x0, y0) * (1 - ax) + zAt(x0 + 1, y0) * ax) * (1 - ay) + (zAt(x0, y0 + 1) * (1 - ax) + zAt(x0 + 1, y0 + 1) * ax) * ay);
  }
  const synTex = new THREE.DataTexture(synA, sw, sh, THREE.RGBAFormat, THREE.HalfFloatType);
  synTex.minFilter = synTex.magFilter = THREE.LinearFilter; synTex.needsUpdate = true;
  // coarse occupancy: 8x8x8 blocks that hold any visible light or dust (grown by one block)
  const B = 8, MB = Math.ceil(M / B), occ0 = new Uint8Array(MB * MB * MB), occ = new Uint8Array(MB * MB * MB * 4);
  const logR = Math.log1p(meta.emax / meta.e0), eThr = (qs.has("ethr") ? +qs.get("ethr") : 0.002) * meta.scale, xThr = qs.has("xthr") ? +qs.get("xthr") : 0.02;
  const vThr = Math.log1p(eThr / meta.e0) / logR * 255, aThr = Math.sqrt(xThr / meta.xmax) * 255;
  for (let z = 0; z < M; z++) for (let y = 0; y < M; y++) for (let x = 0; x < M; x++) {
    const o = ((z * M + y) * M + x) * 4;
    if (vol[o] > vThr || vol[o + 1] > vThr || vol[o + 2] > vThr || vol[o + 3] > aThr) occ0[((z / B | 0) * MB + (y / B | 0)) * MB + (x / B | 0)] = 1;
  }
  let nOcc = 0;
  for (let z = 0; z < MB; z++) for (let y = 0; y < MB; y++) for (let x = 0; x < MB; x++) {
    let on = 0;
    for (let dz = -1; dz <= 1 && !on; dz++) for (let dy = -1; dy <= 1 && !on; dy++) for (let dx = -1; dx <= 1 && !on; dx++) {
      const X = x + dx, Y = y + dy, Z = z + dz;
      if (X >= 0 && Y >= 0 && Z >= 0 && X < MB && Y < MB && Z < MB && occ0[(Z * MB + Y) * MB + X]) on = 1;
    }
    occ[((z * MB + y) * MB + x) * 4] = on * 255; nOcc += on;
  }
  console.log("volume occupancy", (nOcc / MB ** 3).toFixed(2));
  const occTex = new THREE.Data3DTexture(occ, MB, MB, MB);
  occTex.format = THREE.RGBAFormat; occTex.minFilter = occTex.magFilter = THREE.NearestFilter; occTex.unpackAlignment = 1; occTex.needsUpdate = true;
  const style = styleFor($("detStyle").value, name);
  const detTex = await loadDetail(style);
  const dfTex = await loadTex3D("dustfil.png");
  const lanesTex = await new THREE.TextureLoader().loadAsync(base + "lanes.png");   // RGB, flipY: v = 0 at the bottom
  lanesTex.minFilter = lanesTex.magFilter = THREE.LinearFilter; lanesTex.generateMipmaps = false; lanesTex.colorSpace = THREE.NoColorSpace;
  const { quad, mat } = makeVolume(meta, vol, fineTex, synTex, occTex, detTex);
  mat.uniforms.uDF.value = dfTex;
  mat.uniforms.uLanes.value = lanesTex;
  // which detail style goes where: soft weights (RGB, sum 1) from the photo's local texture, photo frame, v = 0 at the bottom
  const dwTex = await new THREE.TextureLoader().loadAsync(base + "dstyle.png");
  dwTex.minFilter = dwTex.magFilter = THREE.LinearFilter; dwTex.generateMipmaps = false; dwTex.colorSpace = THREE.NoColorSpace;
  mat.uniforms.uDetW.value = dwTex; mat.uniforms.uDetMix.value = DETAIL[style].mix ? 1 : 0;
  if (token !== loadToken) { for (const t of [fineTex, synTex, occTex, mat.uniforms.uVol.value]) t.dispose(); quad.userData.dispose(); quad.geometry.dispose(); quad.material.dispose(); mat.dispose(); return null; }
  scene.add(quad);
    const stars = makeStars(meta, cat, mat, vol); scene.add(stars);
  const frame = makeFrame(meta.h); frame.visible = $("toggleFrame").classList.contains("on"); scene.add(frame);
  stars.visible = $("toggleStars").classList.contains("on");
  mat.uniforms.uExp.value = +$("exp").value; mat.uniforms.uDust.value = +$("dust").value;
  mat.uniforms.uDetAmp.value = +$("det").value;
  mat.uniforms.uBK.value = 9 * +$("bands").value;
  if (!qs.has("nolanes")) mat.uniforms.uLK.value = +$("lanes").value;
  await applyDetail(mat, style);
  return { quad, mat, stars, frame, tex: [fineTex, synTex, occTex, lanesTex, dwTex, mat.uniforms.uVol.value] };
}

function disposeScene(sc) {
  for (const o of [sc.quad, sc.stars, sc.frame]) { scene.remove(o); o.geometry.dispose(); o.material.dispose(); }
  sc.quad.userData.dispose(); sc.mat.dispose();
  for (const t of sc.tex) t.dispose();
}

// the shared controls, as the Milky Way renderer's settings
function syncMW() {
  if (!mw) return; const on = (id) => $(id).classList.contains("on");
  Object.assign(mw.ui, { exp: +$("exp").value, dust: +$("dust").value, glow: +$("mwglow").value, fil: +$("fil").value, stars: on("toggleStars") ? +$("mwstars").value : 0, front: on("toggleDetail") ? 1 : 0, frame: on("toggleFrame") });
  if (mwOn) window.__force = true;
}

// the photo's own viewpoint, at rest
function goHome() {
  auto = false; $("tour").classList.remove("on");
  controls.enableDamping = false; controls.update(); controls.enableDamping = true;   // drop what is left of a drag
  controls.target.set(0, 0, 0); camera.position.set(0, 0, homeDist()); controls.update();
}

// every scene opens still and head-on, like the photo; ?az= picks another opening view for the first one
let firstLoad = true;
async function loadScene(name) {
  if (!SCENES[name]) name = DEFAULT_SCENE;
  const token = ++loadToken, info = SCENES[name]; sceneName = name; if (info.gal) orientSky(name);
  setLens();
  if (!(firstLoad && qs.has("az"))) goHome();
  firstLoad = false; controls.enabled = false;   // a drag on the loading screen would spoil the opening view
  $("scene").value = name; $("title").textContent = info.title; $("blurb").textContent = info.blurb; $("credit").textContent = info.credit;
  $("status").textContent = "Loading simulation…"; $("openRender").disabled = true;
  if (cur) { disposeScene(cur); cur = null; }
  if (mw) { mwOn = false; mw.clear(); }
  const remember = () => { const u = new URL(location.href); u.searchParams.set("scene", name); history.replaceState(null, "", u); $("status").textContent = ""; $("openRender").disabled = false; controls.enabled = true; };
  if (info.milkyWay) {
    renderer.clear();
    mw = mwMade[mwKind()] ||= (info.kind === "crab" ? createCrab : createMilkyWay)(renderer); syncMW();
    if (!await mw.load(name, () => token === loadToken)) return;
    mwOn = true; window.__force = true; remember(); return;
  }
  $("detStyle").querySelector('option[value="scene"]').disabled = !hasSceneDetail(name);
  $("detStyle").value = userStyle ? styleFor(userStyle, name) : sceneDefault(name);
  const sc = await buildScene(name, token);
  if (!sc || token !== loadToken) { if (sc) disposeScene(sc); return; }
  cur = sc; window.__force = true;
  remember();
}

(async () => {
  if (qs.has("noframe")) $("toggleFrame").classList.remove("on");
  const slider = (id, out, fn) => $(id).addEventListener("input", () => { const v = +$(id).value; $(out).textContent = v.toFixed(1) + "×"; fn(v); });
  slider("exp", "vExp", (v) => cur && (cur.mat.uniforms.uExp.value = v));
  slider("dust", "vDust", (v) => cur && ((cur.mat.uniforms.uDust.value = v), (cur.quad.userData.normDirty = true)));
  slider("bands", "vBands", (v) => cur && ((cur.mat.uniforms.uBK.value = 9 * v), (cur.quad.userData.normDirty = true)));
  // sky brightness, relative to the default; moving it also turns the sky on
  slider("skyb", "vSky", (v) => { skyU.uBright.value = 0.6 * v; if (!sky.visible) { sky.visible = true; $("toggleSky").classList.add("on"); } });
  slider("lanes", "vLanes", (v) => cur && ((cur.mat.uniforms.uLK.value = v), (cur.quad.userData.normDirty = true)));
  slider("det", "vDet", (v) => cur && ((cur.mat.uniforms.uDetAmp.value = v), (cur.quad.userData.normDirty = true)));
  const toggle = (id, fn) => $(id).addEventListener("click", () => fn($(id).classList.toggle("on")));
  toggle("toggleStars", (on) => cur && (cur.stars.visible = on));
  toggle("toggleFrame", (on) => cur && (cur.frame.visible = on));
  for (const id of ["exp", "dust"]) $(id).addEventListener("input", syncMW);
  slider("mwstars", "vMwstars", syncMW); slider("mwglow", "vMwglow", syncMW); slider("fil", "vFil", syncMW);
  $("toggleDetail").addEventListener("click", () => { $("toggleDetail").classList.toggle("on"); syncMW(); });
  for (const id of ["toggleStars", "toggleFrame"]) $(id).addEventListener("click", syncMW);
  // controls can be hidden (they start hidden on small screens) and the page can go full screen
  const icoMenu = '<svg viewBox="0 0 24 24"><path d="M4 7h16M4 12h16M4 17h16"/></svg>', icoClose = '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>';
  // the two buttons head the controls when they show, and stay in the same corner when they are hidden
  const setUI = (show) => { document.body.classList.toggle("hideui", !show); $("btnUI").innerHTML = show ? icoClose : icoMenu;
    if (show) $("panel").prepend($("uibar")); else document.body.appendChild($("uibar")); };
  if (innerWidth < 600) $("panel").appendChild($("credit"));   // small screens: credits go at the end of the panel
  setUI(!(innerWidth < 600 || qs.has("noui")));
  $("btnUI").addEventListener("click", () => setUI(document.body.classList.contains("hideui")));
  const toast = (t) => { $("toast").textContent = t; $("toast").style.display = "block"; clearTimeout(toast.h); toast.h = setTimeout(() => ($("toast").style.display = "none"), 4000); };
  const fsEl = () => document.fullscreenElement || document.webkitFullscreenElement;
  const icoFS = '<svg viewBox="0 0 24 24"><path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"/></svg>', icoFSx = '<svg viewBox="0 0 24 24"><path d="M9 4v5H4M20 9h-5V4M15 20v-5h5M4 15h5v5"/></svg>';
  $("btnFS").addEventListener("click", async () => {
    try {
      if (fsEl()) await (document.exitFullscreen || document.webkitExitFullscreen).call(document);
      else { const e = document.documentElement, rq = e.requestFullscreen || e.webkitRequestFullscreen; if (!rq) throw 0; await rq.call(e, { navigationUI: "hide" }); }
    } catch { setUI(false); toast("This page can't go full screen here (it's inside another page), so the controls are hidden instead. Tap the menu button to bring them back."); }
  });
  for (const ev of ["fullscreenchange", "webkitfullscreenchange"]) document.addEventListener(ev, () => { $("btnFS").innerHTML = fsEl() ? icoFSx : icoFS; dispatchEvent(new Event("resize")); });
  toggle("toggleSky", (on) => { sky.visible = on; window.__force = true; });
  if (qs.has("sky")) { $("toggleSky").classList.add("on"); sky.visible = true; }
  toggle("tour", (on) => { auto = on; if (on) startOrbit(); });
  $("reset").addEventListener("click", goHome);
  controls.addEventListener("start", () => { auto = false; $("tour").classList.remove("on"); });
  $("scene").addEventListener("change", () => loadScene($("scene").value).catch(fail));
  $("quality").value = PERF.mode; $("quality").addEventListener("change", () => { PERF.mode = $("quality").value; window.__force = true; });
  if (qs.has("dstyle")) userStyle = qs.get("dstyle");
  $("detStyle").addEventListener("change", () => { userStyle = $("detStyle").value; setDetailStyle(userStyle).catch(fail); });
  if (qs.has("bstr")) { $("bands").value = qs.get("bstr"); $("vBands").textContent = (+qs.get("bstr")).toFixed(1) + "×"; }
  if (qs.has("lstr")) { $("lanes").value = qs.get("lstr"); $("vLanes").textContent = (+qs.get("lstr")).toFixed(1) + "×"; }
  if (qs.has("damp")) { $("det").value = qs.get("damp"); $("vDet").textContent = (+qs.get("damp")).toFixed(1) + "×"; }
  await loadScene(qs.get("scene") || DEFAULT_SCENE);
  if (qs.has("bench")) {               // timing: render the same frame repeatedly
    const gl = renderer.getContext(), px1 = new Uint8Array(4);
    for (let i = 0; i < 3; i++) { renderer.render(scene, camera); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px1); }
    const n = +qs.get("bench") || 10, ts = performance.now();
    for (let i = 0; i < n; i++) { window.__force = true; renderer.render(scene, camera); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px1); }
    console.log("volume bench ms/frame", ((performance.now() - ts) / n).toFixed(1));
  }
  window.__built = true; window.__setView = (az, el, dist) => {   // for scripted renders (video frames)
    auto = false; $("tour").classList.remove("on"); controls.enableDamping = false; controls.target.set(0, 0, 0);
    camera.position.set(dist * Math.sin(az) * Math.cos(el), dist * Math.sin(el), dist * Math.cos(az) * Math.cos(el)); camera.lookAt(0, 0, 0);
    controls.update(); window.__force = true; };
  window.__view = () => ({ p: camera.position.toArray().map((x) => +x.toFixed(3)), t: controls.target.toArray(), auto });
})().catch(fail);

// the live view fills the window, or the space beside the video dialog while that is open
function layout() {
  if (video.isRendering()) { video.place(); return; }
  const v = video.isOpen() ? video.view() : { w: innerWidth, h: innerHeight };
  camera.aspect = v.w / v.h; camera.fov = v.fov || photoFov(camera.aspect);
  camera.updateProjectionMatrix(); renderer.setSize(v.w, v.h); window.__force = true;
}
addEventListener("resize", () => layout());
let lastT = 0, fpsT = 0, fpsN = 0, lastState = "";
function loopFn(tNow) {
  // frame time while moving drives the resolution used for moving frames (cost goes with the pixel count)
  const dtF = lastT ? tNow - lastT : 0; lastT = tNow;
  if (PERF.drew && lastState === "moving" && dtF > 0 && dtF < 1000) {
    PERF.frameMs = 0.8 * PERF.frameMs + 0.2 * dtF;
    const f = Math.min(1.08, Math.max(0.85, Math.sqrt(PERF.targetMs / PERF.frameMs)));
    PERF.scale = Math.min(PERF.maxScale, Math.max(PERF.minScale, PERF.scale * f));
  }
  lastState = PERF.drew ? PERF.state : ""; PERF.drew = false;
  fpsN++; if (tNow - fpsT > 500) { PERF.fps = fpsN * 1000 / (tNow - fpsT); fpsT = tNow; fpsN = 0; showPerf(); }
  if (video.tick()) { /* the video preview moves the camera */ }
  else if (auto) {
    const t = (performance.now() - t0) / 1000, az = orbit.az + t * 0.12, el = Math.max(-1.45, Math.min(1.45, orbit.el + 0.25 * Math.sin(t * 0.07))), c = controls.target;
    camera.position.set(c.x + orbit.r * Math.sin(az) * Math.cos(el), c.y + orbit.r * Math.sin(el), c.z + orbit.r * Math.cos(az) * Math.cos(el));
    camera.lookAt(c);
  } else controls.update();
  if (mwOn) { camera.updateMatrixWorld(); mw.tick(camera, PERF, window.__force); window.__force = false; return; }
  sky.position.copy(camera.position);      // at infinity
  renderer.render(scene, camera);
}

// ---- video renderer (MP4, drawn at full quality frame by frame on this GPU) ----
const video = createRenderDialog({ renderer, camera, controls, perf: PERF, layout, sceneName: () => sceneName,
  // a slow orbit from the side that settles on the head-on view; the star-field scenes end at the photo's own viewpoint
  presets: () => isMW() ? [{ az: -1.0, el: 0.3, dist: 5.5 }, { az: 0, el: 0, dist: MW_HOME }] : [{ az: -1.0, el: 0.3, dist: 2.3 }, { az: 0, el: 0, dist: 1.35 }],
  fov: () => isMW() ? mwFov(1, 0.5) : FOV,
  drawFull() {
    const mode = PERF.mode; PERF.mode = "full"; window.__force = true;
    if (mwOn) mw.draw(camera, undefined, 1, false); else { sky.position.copy(camera.position); renderer.render(scene, camera); }
    PERF.mode = mode;
  },
  // the dashed photo frame is never part of a video, so it hides while one is set up
  showFrame(on) { const v = on && $("toggleFrame").classList.contains("on"); if (cur) cur.frame.visible = v; if (mw) mw.ui.frame = v; window.__force = true; },
  stopOrbit() { auto = false; $("tour").classList.remove("on"); },
  stopLoop: () => renderer.setAnimationLoop(null), startLoop: () => renderer.setAnimationLoop(loopFn),
  custom: { W: +qs.get("vidw"), H: +qs.get("vidh"), fps: +qs.get("vidfps") } });      // ?vidw=&vidh=&vidfps= for quick tests
$("openRender").addEventListener("click", () => video.show());
window.__video = video;
renderer.setAnimationLoop(loopFn);

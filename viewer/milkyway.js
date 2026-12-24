// Milky Way scenes: a star field with dust clouds in front of and between the stars, made from Roman's galactic centre photo.
// Separate from the nebula renderer: it has its own passes and only shares the WebGL renderer, the camera and the controls.
// Data: data/mw_*/, built by the milkyway-core pipeline
import * as THREE from "three";

async function pixels(url) {
  const r = await fetch(url); if (!r.ok) throw new Error(url + " " + r.status);
  const b = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const c = new OffscreenCanvas(b.width, b.height), x = c.getContext("2d", { willReadFrequently: true });
  x.drawImage(b, 0, 0); return x.getImageData(0, 0, b.width, b.height);
}
function tex2(img) {
  const t = new THREE.DataTexture(new Uint8Array(img.data.buffer), img.width, img.height, THREE.RGBAFormat);
  t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; return t;
}
const COMMON = /* glsl */`
precision highp float; precision highp sampler3D;
uniform float uDC, uEXT, uZ0, uZ1;
vec2 photoUV(vec3 p) { float k = uDC / (uDC - p.z) / uEXT; return vec2(p.x * k + 0.5, 0.5 - p.y * k); }
float edge(vec3 p) { vec2 q = p.xy * p.xy; float r = sqrt(sqrt(dot(q, q))); return 1.0 - smoothstep(0.58, 0.76, r); }
// 1 on the head-on line, 0 about 12 degrees away from it
float frontness(vec3 cam, vec3 p) { return smoothstep(0.978, 0.9995, dot(normalize(cam - p), normalize(vec3(0.0, 0.0, uDC) - p))); }
const float SL = 12.0, SR = 0.95;   // slices of optical depth along each view ray, +-SR around the centre
`;
// One march per frame: the glow, plus the dust's optical depth so far at 12 distances along each ray. Every star
// then looks up how much dust lies between it and the camera, instead of marching the dust itself
const MARCH = COMMON + /* glsl */`
layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1; layout(location = 2) out vec4 o2; layout(location = 3) out vec4 o3;
uniform sampler3D uDust, uEmis; uniform vec3 uER;   // uER: near and far end of the glow volume, brightest value (0 = evenly spread glow)
uniform sampler2D uGlow, uNeb, uZc; uniform mat4 uInv; uniform vec3 uCam; uniform float uVM, uStep, uDustK, uGlowK, uBody, uGold;
in vec2 vUv;
const vec3 KR = vec3(0.80, 1.0, 1.12);
void main() {
  vec4 w = uInv * vec4(vUv * 2.0 - 1.0, 1.0, 1.0); vec3 d = normalize(w.xyz / w.w - uCam), o = uCam;
  vec3 lo = vec3(-0.9, -0.9, -1.05), hi = vec3(0.9, 0.9, 0.85), a = (lo - o) / d, b = (hi - o) / d, mn = min(a, b), mx = max(a, b);
  float t0 = max(max(mn.x, mn.y), max(mn.z, 0.0)), t1 = min(min(mx.x, mx.y), mx.z);
  float s[12]; for (int i = 0; i < 12; i++) s[i] = 0.0;
  float turn = uGold * smoothstep(0.999, 0.85, dot(normalize(uCam), vec3(0.0, 0.0, 1.0)));
  vec3 L = vec3(0.0); float tau = 0.0, tc = length(uCam) - SR, ds = 2.0 * SR / SL; int k = 0;
  if (t1 > t0) {
    float n = ceil((t1 - t0) / uStep), dt = (t1 - t0) / n, jit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    // the glow, nebula and cloud-depth maps are smooth: look them up every third step, the dust at every step
    vec3 g = vec3(0.0), nb = vec3(0.0); vec2 zm = vec2(0.0); float rho = 0.0; int c3 = 0;
    for (float i = 0.0; i < n; i += 1.0) {
      float t = t0 + (i + jit) * dt; vec3 p = o + d * t;
      while (k < 12 && t > tc + ds * (float(k) + 1.0)) { s[k] = tau; k++; }
      vec2 uv = photoUV(p); if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) continue;
      float e = edge(p); if (e <= 0.0) continue;
      if (c3 == 0) { g = textureLod(uGlow, uv, 0.0).rgb; g *= g; zm = textureLod(uZc, uv, 0.0).rg; nb = textureLod(uNeb, uv, 0.0).rgb;
        if (uER.z > 0.0) { rho = textureLod(uEmis, vec3(uv, (p.z - uER.x) / (uER.y - uER.x)), 0.0).r; rho *= rho * uER.z; } else { float r = (p.z + 0.06) / 0.34; rho = exp(-0.5 * r * r) / 0.85226; }
        // in the photo, the brighter the glow, the more golden it is. Bright patches seen from elsewhere should be too,
        // so turn the red ones towards gold as the view leaves the head-on line
        g *= 1.0 + turn * clamp(1.0 - 1.25 * g.g / max(g.r, 0.001), 0.0, 1.0) * mix(0.25, 1.0, smoothstep(0.4, 1.8, rho)) * vec3(-0.12, 1.0, 0.45); } c3 = c3 == 2 ? 0 : c3 + 1;
      float od = 0.0; vec3 T = exp(-tau * KR);
      if (p.z > uZ0 && p.z < uZ1) {
        float q = textureLod(uDust, vec3(uv, (p.z - uZ0) / (uZ1 - uZ0)), 0.0).r; od = q * q * uVM * e * dt * uDustK;
        // nebulae lit inside the dust: a soft clump at the dust's depth
        if (nb.r + nb.b > 0.05) { float z = (p.z - (zm.r * (uZ1 - uZ0) + uZ0) - 0.05) / 0.022; L += T * nb * nb * exp(-0.5 * z * z) / 0.05515 * dt * e; }
      }
      float inFront = 1.0 / (1.0 + exp(-(p.z - (zm.r * (uZ1 - uZ0) + uZ0)) / 0.03));
      vec3 mid = exp(-0.5 * od * KR);
      L += T * mid * g * rho * mix(1.0, zm.g, inFront) * dt * e * uGlowK;
      L += T * uBody * vec3(0.024, 0.027, 0.074) * (1.0 - exp(-od));
      tau += od;
    }
  }
  for (; k < 12; k++) s[k] = tau;
  o0 = vec4(L, tau); o1 = vec4(s[0], s[1], s[2], s[3]); o2 = vec4(s[4], s[5], s[6], s[7]); o3 = vec4(s[8], s[9], s[10], s[11]);
}`;
const LOOK = /* glsl */`
float pick(vec4 v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
float depthTau(sampler2D a, sampler2D b, sampler2D c, mat4 vp, vec3 cam, vec3 p) {
  vec4 q = vp * vec4(p, 1.0); vec2 uv = q.xy / q.w * 0.5 + 0.5;
  vec4 A = textureLod(a, uv, 0.0), B = textureLod(b, uv, 0.0), C = textureLod(c, uv, 0.0);
  float f = clamp((distance(cam, p) - length(cam) + SR) / (2.0 * SR) * SL - 1.0, -1.0, 10.999);
  int i = int(floor(f)); float w = f - float(i), x, y;
  x = i < 0 ? 0.0 : pick(i < 4 ? A : i < 8 ? B : C, i & 3); i++;
  y = pick(i < 4 ? A : i < 8 ? B : C, i & 3); return mix(x, y, w);
}
uniform sampler2D uA, uB, uC, uHA, uHB, uHC; uniform mat4 uVP, uHVP; uniform vec3 uCam, uHCam; uniform float uPx, uN, uStarK, uFront;
const vec3 KR = vec3(0.80, 1.0, 1.12);
const float SOFT = 0.12;   // near the front, this share of the star light is part of the glow detail instead of sharp points
// photo flux -> flux from here: undo the head-on dust, apply the dust on this line of sight
vec3 cam_(vec3 p) { return uCam - p; }
vec3 dim(vec3 p, float hidden) {
  float tv = depthTau(uA, uB, uC, uVP, uCam, p), th = hidden > 0.5 ? 0.0 : depthTau(uHA, uHB, uHC, uHVP, uHCam, p);
  // stars filled in behind the dust are not in the photo: they appear only once the view leaves the head-on line
  float show = hidden > 0.5 ? smoothstep(0.9995, 0.97, dot(normalize(cam_(p)), normalize(uHCam - p))) : 1.0;
  // head-on, neighbouring stars sit side by side; from elsewhere they overlap at random and pile up, so ease them down
  float off = smoothstep(0.999, 0.85, dot(normalize(uCam - p), normalize(uHCam - p)));
  return show * mix(1.0, 0.72, off) * (1.0 - SOFT * uFront * frontness(uCam, p)) * exp(min(th - tv, 0.8) * KR);
}`;
const STARV = COMMON + LOOK + /* glsl */`
in vec3 aCol; in vec2 aSH; out vec3 vC; out float vS;
void main() {
  vec3 p = position; gl_Position = uVP * vec4(p, 1.0);
  float K = uPx / gl_Position.w * uEXT / uN, sg = sqrt(aSH.x * aSH.x * K * K + 0.09);
  vC = aCol * dim(p, aSH.y) * edge(p) * uStarK * K * K / (6.2832 * sg * sg);
  float sz = clamp(ceil(sg * 5.0), 2.0, 40.0); vS = sz / sg; gl_PointSize = sz;
  if (max(vC.r, max(vC.g, vC.b)) < 0.0008) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}`;
const STARF = `precision highp float; in vec3 vC; in float vS; out vec4 o; void main() { vec2 q = (gl_PointCoord - 0.5) * vS; o = vec4(vC * exp(-0.5 * dot(q, q)), 1.0); }`;
const BIGV = COMMON + LOOK + /* glsl */`
in vec3 aCol; in float aR; out vec3 vC; out float vR;
void main() { vec3 p = position; gl_Position = uVP * vec4(p, 1.0); float r = aR * uEXT * uPx / gl_Position.w;
  vC = aCol * dim(p, 0.0) * edge(p) * uStarK; vR = max(r, 0.6); gl_PointSize = min(vR * 16.0, 400.0); vC *= min(1.0, r / 0.6); }`;
const BIGF = /* glsl */`precision highp float; in vec3 vC; in float vR; out vec4 o;
void main() { vec2 q = (gl_PointCoord - 0.5) * 16.0; float r = length(q), a = atan(q.y, q.x) + 0.26;
  float sp = 0.0; for (int i = 0; i < 6; i++) { float t = float(i) * 0.5236; float off = abs(q.x * sin(t) - q.y * cos(t)); sp += (i % 2 == 0 ? 1.0 : 0.45) * exp(-off * off * 14.0); }
  float f = 1.0 - smoothstep(5.0, 8.0, r);
  o = vec4((mix(vC, vec3(1.0), exp(-r * r * 0.7)) * 1.5 * exp(-0.9 * r * r) + vC * (0.45 * exp(-r * 0.95) + 0.28 * sp * exp(-r * 0.55))) * f, 1.0); }`;
const QV = `out vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;
// soft highlight clip on the brightest channel, so crowded yellow stars stay yellow instead of burning to white
const OUTF = `precision highp float; uniform sampler2D uT; uniform float uExp; in vec2 vUv; out vec4 o; void main() { vec3 c = texture(uT, vUv).rgb * uExp; float m = max(c.r, max(c.g, c.b));
  if (m > 0.75) { float k = 1.0 - 0.25 * exp(-(m - 0.75) / 0.25); c = mix(c * k / m, vec3(k), 0.35 * (1.0 - exp(-(m - 0.75) * 0.35))); } o = vec4(c, 1.0); }`;
// The glow, enlarged to full size. Near the front view it also gets the photo's fine detail and colour back: uDet holds
// photo / model for the glow (log scale), laid on the dust's own depth, and it fades out as the view turns away
const COPYF = COMMON + `uniform sampler2D uT, uDet, uZc; uniform mat4 uInv; uniform vec3 uCam; uniform float uFront; in vec2 vUv; out vec4 o;
void main() { vec3 c = texture(uT, vUv).rgb;
  if (uFront > 0.0) {
    vec4 w = uInv * vec4(vUv * 2.0 - 1.0, 1.0, 1.0); vec3 d = normalize(w.xyz / w.w - uCam), p = uCam + d * ((-0.06 - uCam.z) / d.z); vec2 uv = photoUV(p);
    float f = d.z < -0.5 ? uFront * frontness(uCam, p) : 0.0;
    if (f > 0.0) { p = uCam + d * ((texture(uZc, uv).r * (uZ1 - uZ0) + uZ0 - uCam.z) / d.z); uv = photoUV(p); c *= exp2((texture(uDet, uv).rgb - 0.5) * 4.0 * f); }
  }
  o = vec4(c, 1.0); }`;

const FINE = 0.0065, COARSE = 0.011;                       // ray step at rest and while the view moves
const HALF = 0.53, N = 3600, EXT = 1.5, DC = 4.6, Z0 = -0.55, Z1 = 0.65;   // same for every scene
// The home view always sits at the photo's own viewpoint, where stars, glow and photo detail line up; a portrait screen
// widens the lens so the photo's width fits. half: how much of the photo (unit wide) reaches the edge of the short side.
export const MW_HOME = DC;
export const mwFov = (aspect, half = HALF) => (2 * Math.atan(half / DC / Math.min(1, aspect)) * 180) / Math.PI;

export function createMilkyWay(renderer) {
  const gl = renderer.getContext(); gl.getExtension("EXT_color_buffer_float"); gl.getExtension("EXT_color_buffer_half_float");
  const quadScene = new THREE.Scene(), quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2)); quad.frustumCulled = false; quadScene.add(quad);
  const qcam = new THREE.Camera();
  const raw = (vs, fs, uniforms, extra) => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: vs, fragmentShader: fs, uniforms, depthTest: false, depthWrite: false, blending: THREE.NoBlending, ...extra });
  const deepRT = (w, h) => new THREE.WebGLRenderTarget(w, h, { count: 4, type: THREE.HalfFloatType, depthBuffer: false });
  const ui = { dust: 1, glow: 1, stars: 1, exp: 1, front: 1, frame: false };
  let rt = null, accum = null, size = new THREE.Vector2(), loaded = false, last = "", rough = false;
  async function read(id) {
  const dir = `./data/${id}/`;
  const meta = await (await fetch(dir + "meta.json")).json();
  const { NU, NZ, cols, parts } = meta, vol = new Uint8Array(NU * NU * NZ), PZ = parts ? NZ / parts : NZ;
  // the dust volume comes as image tiles, one per depth slice; unpack one file at a time to keep memory low
  const dustJob = (async () => { for (let k = 0; k < (parts || 1); k++) {
    const im = await pixels(`${dir}dust${k}.png`), W = im.width, src = im.data;
    for (let z = 0; z < PZ; z++) { const ox = (z % cols) * NU, oy = Math.floor(z / cols) * NU;
      for (let y = 0; y < NU; y++) { let i = ((oy + y) * W + ox) * 4, j = ((k * PZ + z) * NU + y) * NU; for (let x = 0; x < NU; x++, i += 4) vol[j++] = src[i]; } } } })();
  let te = null;
  if (meta.EM) { const im = await pixels(dir + "emis.png"), E = meta.NE, v = new Uint8Array(E * E * meta.NEZ); let j = 0;
    for (let z = 0; z < meta.NEZ; z++) for (let y = 0; y < E; y++) { let i = (((z >> 4) * E + y) * im.width + (z & 15) * E) * 4; for (let x = 0; x < E; x++, i += 4) v[j++] = im.data[i]; }
    te = new THREE.Data3DTexture(v, E, E, meta.NEZ); te.format = THREE.RedFormat; te.minFilter = te.magFilter = THREE.LinearFilter; te.unpackAlignment = 1; te.needsUpdate = true; }
  const [glow, neb, zc, st, det] = await Promise.all([...["glow.png", "neb.png", "zc.png", "stars.png"].map((n) => pixels(dir + n)), pixels(dir + "detail.jpg"), dustJob]);
  const t3 = new THREE.Data3DTexture(vol, NU, NU, NZ); t3.format = THREE.RedFormat; t3.minFilter = t3.magFilter = THREE.LinearFilter; t3.unpackAlignment = 1; t3.needsUpdate = true;
  return { meta, te, t3, tex: [glow, neb, zc, det].map(tex2), st };
  }
  const base = { uDC: { value: DC }, uEXT: { value: EXT }, uZ0: { value: Z0 }, uZ1: { value: Z1 } };
  const march = raw(QV, MARCH, { ...base, uDust: { value: null }, uEmis: { value: null }, uER: { value: new THREE.Vector3() }, uGlow: { value: null }, uNeb: { value: null }, uZc: { value: null }, uInv: { value: new THREE.Matrix4() }, uCam: { value: new THREE.Vector3() },
    uVM: { value: 1 }, uStep: { value: FINE }, uDustK: { value: 1 }, uGlowK: { value: 1 }, uBody: { value: 1 }, uGold: { value: 0.85 } });
  const LR = Math.log(200 / 0.02);
  const lut = Float32Array.from({ length: 256 }, (_, i) => (i ? 0.02 * Math.exp((i / 255) * LR) : 0));
  const world = (u, v, z, a, o) => { const k = (EXT * (DC - z)) / DC; a[o] = (u - 0.5) * k; a[o + 1] = (0.5 - v) * k; a[o + 2] = z; };
  const g = new THREE.BufferGeometry(), bg = new THREE.BufferGeometry(); let n = 0;
  function apply({ meta, te, t3, tex, st }) {
  const S = st.data; n = meta.n; const pos = new Float32Array(n * 3), col = new Float32Array(n * 3), sh = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) { const p = i * 16;
    world((S[p] * 256 + S[p + 1]) / 65535, (S[p + 2] * 256 + S[p + 4]) / 65535, ((S[p + 5] * 256 + S[p + 6]) / 65535) * 2.4 - 1.2, pos, i * 3);
    sh[i * 2] = (S[p + 8] / 255) * 4; sh[i * 2 + 1] = S[p + 9] > 127 ? 1 : 0;
    col[i * 3] = lut[S[p + 10]]; col[i * 3 + 1] = lut[S[p + 12]]; col[i * 3 + 2] = lut[S[p + 13]]; }
  g.dispose(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("aCol", new THREE.BufferAttribute(col, 3)); g.setAttribute("aSH", new THREE.BufferAttribute(sh, 2));
  const bp = new Float32Array(meta.big.length * 3), bc = new Float32Array(meta.big.length * 3), br = new Float32Array(meta.big.length);
  meta.big.forEach(([u, v, z, r, ...c], i) => { world(u, v, z, bp, i * 3); bc.set(c, i * 3); br[i] = r; });
  bg.dispose(); bg.setAttribute("position", new THREE.BufferAttribute(bp, 3)); bg.setAttribute("aCol", new THREE.BufferAttribute(bc, 3)); bg.setAttribute("aR", new THREE.BufferAttribute(br, 1));
  const u = march.uniforms; u.uDust.value?.dispose(); u.uEmis.value?.dispose(); u.uEmis.value = te; u.uER.value.set(meta.EZ0 || 0, meta.EZ1 || 1, meta.EM || 0); for (const k of ["uGlow", "uNeb", "uZc"]) u[k].value?.dispose(); copy.uniforms.uDet.value?.dispose();
  u.uDust.value = t3; [u.uGlow.value, u.uNeb.value, u.uZc.value, copy.uniforms.uDet.value] = tex; copy.uniforms.uZc.value = tex[2]; u.uVM.value = meta.VM;
  }
  const head = deepRT(1280, 1280), hc = new THREE.PerspectiveCamera((2 * Math.atan(EXT / 2 / DC) * 180) / Math.PI, 1, 0.05, 50); hc.position.z = DC; hc.updateMatrixWorld();
  const vp = (c) => new THREE.Matrix4().multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse);
  const su = { ...base, uA: { value: null }, uB: { value: null }, uC: { value: null }, uHA: { value: head.textures[1] }, uHB: { value: head.textures[2] }, uHC: { value: head.textures[3] },
    uVP: { value: new THREE.Matrix4() }, uHVP: { value: vp(hc) }, uCam: march.uniforms.uCam, uHCam: { value: hc.position.clone() }, uPx: { value: 1 }, uN: { value: N }, uStarK: { value: 1 }, uFront: { value: 1 } };
  const add = { blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, transparent: true };
  const pts = new THREE.Points(g, raw(STARV, STARF, su, add)); pts.frustumCulled = false;
  const bpts = new THREE.Points(bg, raw(BIGV, BIGF, su, add)); bpts.frustumCulled = false;
  const stars = new THREE.Scene(); stars.add(pts, bpts);
  const copy = raw(QV, COPYF, { ...base, uT: { value: null }, uDet: { value: null }, uZc: { value: null }, uInv: march.uniforms.uInv, uCam: march.uniforms.uCam, uFront: su.uFront }), out = raw(QV, OUTF, { uT: { value: null }, uExp: { value: 1 } });
  const pass = (mat, target) => { quad.material = mat; renderer.setRenderTarget(target); renderer.render(quadScene, qcam); };
  function setCam(c) { march.uniforms.uCam.value.setFromMatrixPosition(c.matrixWorld); march.uniforms.uInv.value.copy(vp(c)).invert(); }
  const frameLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5], [-.5, -.5]].map(([x, y]) => new THREE.Vector3(x, y, 0))),
    new THREE.LineDashedMaterial({ color: 0x6688aa, dashSize: 0.02, gapSize: 0.015, transparent: true, opacity: 0.6, depthTest: false }));
  frameLine.computeLineDistances(); const over = new THREE.Scene(); over.add(frameLine);

  function clear() {                                          // free the scene's graphics memory
    loaded = false; const u = march.uniforms, c = copy.uniforms;
    for (const x of [u.uDust, u.uEmis, u.uGlow, u.uNeb, u.uZc, c.uDet]) { x.value?.dispose(); x.value = null; }
    c.uZc.value = null; g.dispose(); bg.dispose(); for (const o of [g, bg]) for (const k of Object.keys(o.attributes)) o.deleteAttribute(k);
    rt?.dispose(); accum?.dispose(); rt = accum = null; head.dispose();
  }
  // keep() says whether this load is still wanted once the files are in
  async function load(id, keep) {
    const d = await read(id);
    if (!keep()) { for (const t of [d.t3, d.te, ...d.tex]) t?.dispose(); return false; }
    clear(); apply(d); const auto = renderer.autoClear; renderer.autoClear = false;
    march.uniforms.uStep.value = FINE; march.uniforms.uDustK.value = 1; march.uniforms.uGlowK.value = 1; setCam(hc); pass(march, head);
    renderer.setRenderTarget(null); renderer.autoClear = auto; loaded = true; last = ""; return true;
  }
  // k: size of the dust and glow image, relative to half the screen resolution
  function draw(camera, step = FINE, k = 1, frame = ui.frame) {
    if (!loaded) return;
    const s = renderer.getDrawingBufferSize(new THREE.Vector2()), auto = renderer.autoClear; renderer.autoClear = false;
    if (!accum || s.x !== size.x || s.y !== size.y) { size.copy(s); rt?.dispose(); accum?.dispose(); rt = deepRT(1, 1); accum = new THREE.WebGLRenderTarget(s.x, s.y, { type: THREE.HalfFloatType, depthBuffer: false }); }
    const w = Math.max(1, Math.round(Math.ceil(s.x / 2) * k)), h = Math.max(1, Math.round(Math.ceil(s.y / 2) * k)); if (rt.width !== w || rt.height !== h) rt.setSize(w, h);
    camera.updateMatrixWorld(); setCam(camera); march.uniforms.uStep.value = step;
    march.uniforms.uDustK.value = ui.dust; march.uniforms.uGlowK.value = ui.glow; su.uStarK.value = ui.stars; su.uFront.value = ui.front; out.uniforms.uExp.value = ui.exp;
    pass(march, rt); copy.uniforms.uT.value = rt.textures[0]; pass(copy, accum);
    su.uA.value = rt.textures[1]; su.uB.value = rt.textures[2]; su.uC.value = rt.textures[3];
    su.uVP.value.copy(vp(camera)); su.uPx.value = s.y / (2 * Math.tan((camera.fov * Math.PI) / 360));
    if (ui.stars > 0) { renderer.setRenderTarget(accum); renderer.render(stars, qcam); }
    out.uniforms.uT.value = accum.texture; pass(out, null); if (frame) renderer.render(over, camera);
    renderer.autoClear = auto;
  }
  // one turn of the live loop: draws only when something changed, coarser while the view moves. PERF is the viewer's speed control
  function tick(camera, PERF, force) {
    const key = camera.matrixWorld.elements.map((v) => v.toFixed(5)).join() + camera.aspect.toFixed(4) + renderer.domElement.width;
    const moved = key !== last; if (!moved && !force && !rough) return;
    if (PERF.mode === "full" || (!moved && PERF.mode !== "fast")) { draw(camera); PERF.state = "sharp"; rough = false; }
    else { draw(camera, COARSE, Math.max(0.4, Math.round(PERF.scale * 10) / 10)); PERF.state = "moving"; rough = PERF.mode !== "fast"; }
    PERF.drew = true; last = key;
  }
  return { ui, load, clear, draw, tick, frameLine, stars: () => n };
}

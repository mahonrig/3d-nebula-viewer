// Lock-screen video: renders a fixed camera move frame by frame at full quality, off the live loop,
// and encodes it to H.264 MP4 in the browser (WebCodecs + mp4-muxer), then offers it as a download.
import { Muxer, ArrayBufferTarget } from "mp4-muxer";

export const VIDEO = { W: 1080, H: 2340, fps: 30, secs: 14, hold: 2,
  // slow orbit from the side, easing into the head-on view; dist 1.35 lets the photo's height fill a portrait screen
  from: { az: -1.0, el: 0.3, dist: 2.3 }, to: { az: 0, el: 0, dist: 1.35 } };

export function videoView(i, V = VIDEO) {
  const n = V.fps * (V.secs - V.hold), t = Math.min(1, i / n);
  const e = 1 - Math.pow(1 - t, 2.4);                       // decelerating, no jolt at the start
  const s = t * t * (3 - 2 * t);                            // the zoom eases in and out
  const lerp = (a, b, x) => a + (b - a) * x;
  return { az: lerp(V.from.az, V.to.az, e), el: lerp(V.from.el, V.to.el, e), dist: lerp(V.from.dist, V.to.dist, s) };
}

async function pickConfig(W, H, fps) {
  for (const codec of ["avc1.640034", "avc1.640033", "avc1.4d0034", "avc1.42003e"])
    for (const hw of ["prefer-hardware", "prefer-software", "no-preference"]) {
      const c = { codec, width: W, height: H, bitrate: 24e6, framerate: fps, hardwareAcceleration: hw, avc: { format: "avc" } };
      try { if ((await VideoEncoder.isConfigSupported(c)).supported) return c; } catch (e) { /* try the next */ }
    }
  return null;
}

// ctx: { renderer, scene, camera, sky, stopLoop(), startLoop(), setFull(on), progress(text) }; returns a Blob
export async function recordVideo(ctx, V = VIDEO) {
  if (!("VideoEncoder" in window)) throw new Error("this browser can't encode video (needs Chrome or Edge)");
  const { renderer, scene, camera, sky } = ctx, W = V.W, H = V.H, N = V.fps * V.secs;
  const cfg = await pickConfig(W, H, V.fps);
  if (!cfg) throw new Error("no H.264 encoder for " + W + "×" + H + " in this browser");
  const muxer = new Muxer({ target: new ArrayBufferTarget(), video: { codec: "avc", width: W, height: H, frameRate: V.fps }, fastStart: "in-memory" });
  let err = null;
  const enc = new VideoEncoder({ output: (chunk, meta) => muxer.addVideoChunk(chunk, meta), error: (e) => { err = e; } });
  enc.configure(cfg);

  const saved = { pr: renderer.getPixelRatio() };
  const oldW = innerWidth, oldH = innerHeight, aspect = camera.aspect, fov = camera.fov, pos = camera.position.clone(), quat = camera.quaternion.clone();
  const lines = []; scene.traverse((o) => { if (o.isLine && o.visible) { lines.push(o); o.visible = false; } });
  ctx.stopLoop(); ctx.setFull(true);
  renderer.setPixelRatio(1); renderer.setSize(W, H, false); camera.aspect = W / H; if (V.fov) camera.fov = V.fov; camera.updateProjectionMatrix();
  const t0 = performance.now();
  try {
    for (let i = 0; i < N; i++) {
      if (ctx.cancelled) throw new Error("cancelled");
      if (err) throw err;
      const v = videoView(i, V);
      camera.position.set(v.dist * Math.sin(v.az) * Math.cos(v.el), v.dist * Math.sin(v.el), v.dist * Math.cos(v.az) * Math.cos(v.el));
      camera.lookAt(0, 0, 0); camera.updateMatrixWorld();
      sky.position.copy(camera.position); window.__force = true;
      if (ctx.draw) ctx.draw(); else renderer.render(scene, camera);
      const f = new VideoFrame(renderer.domElement, { timestamp: Math.round(i * 1e6 / V.fps), duration: Math.round(1e6 / V.fps) });
      enc.encode(f, { keyFrame: i % V.fps === 0 }); f.close();
      while (enc.encodeQueueSize > 3) await new Promise((r) => setTimeout(r, 5));
      await new Promise((r) => setTimeout(r, 0));          // let the page breathe and show progress
      const el = (performance.now() - t0) / 1000, left = el / (i + 1) * (N - i - 1);
      ctx.progress(`Rendering frame ${i + 1} of ${N}, about ${left < 90 ? Math.round(left) + " s" : Math.round(left / 60) + " min"} left`);
    }
    ctx.progress("Encoding…");
    await enc.flush(); if (err) throw err;
    muxer.finalize();
    return new Blob([muxer.target.buffer], { type: "video/mp4" });
  } finally {
    try { enc.close(); } catch (e) { /* already closed */ }
    renderer.setPixelRatio(saved.pr); renderer.setSize(oldW, oldH); camera.aspect = aspect; camera.fov = fov; camera.updateProjectionMatrix();
    camera.position.copy(pos); camera.quaternion.copy(quat);
    for (const o of lines) o.visible = true;
    ctx.setFull(false); window.__force = true; ctx.startLoop();
  }
}

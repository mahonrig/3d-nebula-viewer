// Video renderer: draws a camera move frame by frame at full quality, off the live loop, and encodes it to an
// H.264 MP4 in the browser (WebCodecs + mp4-muxer).
import { Muxer, ArrayBufferTarget } from "mp4-muxer";

// 24 Mbit/s at the phone lock-screen size, and in proportion to the pixel count for the others
export const bitrate = (W, H) => Math.round(Math.max(12e6, Math.min(80e6, 24e6 * W * H / (1080 * 2340))));

export async function pickConfig(W, H, fps) {
  if (!("VideoEncoder" in window)) return null;
  for (const codec of ["avc1.640034", "avc1.640033", "avc1.4d0034", "avc1.42003e"])
    for (const hw of ["prefer-hardware", "prefer-software", "no-preference"]) {
      const c = { codec, width: W, height: H, bitrate: bitrate(W, H), framerate: fps, hardwareAcceleration: hw, avc: { format: "avc" } };
      try { if ((await VideoEncoder.isConfigSupported(c)).supported) return c; } catch (e) { /* try the next */ }
    }
  return null;
}

// V: { W, H, fps, secs, fov }; ctx: { renderer, camera, cancelled, begin(), frame(seconds), end(), progress(done, total, secondsLeft) }
// begin() stops the live view and end() brings it back; frame() places the camera and draws. Returns a Blob
export async function recordVideo(ctx, V) {
  const { renderer, camera } = ctx, { W, H, fps } = V, N = Math.max(2, Math.round(fps * V.secs));
  const cfg = await pickConfig(W, H, fps);
  if (!cfg) throw new Error("this browser can't encode " + W + " × " + H + " video");
  if (ctx.cancelled) throw new Error("cancelled");
  const muxer = new Muxer({ target: new ArrayBufferTarget(), video: { codec: "avc", width: W, height: H, frameRate: fps }, fastStart: "in-memory" });
  let err = null;
  const enc = new VideoEncoder({ output: (chunk, meta) => muxer.addVideoChunk(chunk, meta), error: (e) => { err = e; } });
  const pr = renderer.getPixelRatio();
  try {
    enc.configure(cfg);
    renderer.setPixelRatio(1); renderer.setSize(W, H, false); camera.aspect = W / H; camera.fov = V.fov; camera.updateProjectionMatrix();
    ctx.begin();
    const gl = renderer.getContext();
    if (gl.drawingBufferWidth !== W || gl.drawingBufferHeight !== H) throw new Error("this device can't draw " + W + " × " + H + " frames");
    const t0 = performance.now();
    for (let i = 0; i < N; i++) {
      if (ctx.cancelled) throw new Error("cancelled");
      if (err) throw err;
      ctx.frame(i / fps);
      const f = new VideoFrame(renderer.domElement, { timestamp: Math.round(i * 1e6 / fps), duration: Math.round(1e6 / fps) });
      enc.encode(f, { keyFrame: i % fps === 0 }); f.close();
      while (!err && !ctx.cancelled && enc.encodeQueueSize > 3) await new Promise((r) => setTimeout(r, 5));
      await new Promise((r) => setTimeout(r, 0));          // let the page breathe and show progress
      ctx.progress(i + 1, N, (performance.now() - t0) / 1000 / (i + 1) * (N - i - 1));
    }
    if (err) throw err;
    await enc.flush(); if (err) throw err;
    muxer.finalize();
    return new Blob([muxer.target.buffer], { type: "video/mp4" });
  } finally {
    try { enc.close(); } catch (e) { /* already closed */ }
    renderer.setPixelRatio(pr); ctx.end();
  }
}

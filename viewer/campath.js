// Camera moves for the video renderer: keyframes are orbit views (angles and distance around a target), and the
// move between them is one smooth curve that eases in at the first, out at the last and never overshoots.

// view: { az, el, dist, t: [x, y, z] }
export function viewOf(camera, target) {
  const x = camera.position.x - target.x, y = camera.position.y - target.y, z = camera.position.z - target.z, dist = Math.hypot(x, y, z);
  return { az: Math.atan2(x, z), el: Math.asin(Math.max(-1, Math.min(1, y / dist))), dist, t: [target.x, target.y, target.z] };
}

export function applyView(v, camera, target) {
  target.set(...v.t);
  camera.position.set(v.t[0] + v.dist * Math.sin(v.az) * Math.cos(v.el), v.t[1] + v.dist * Math.sin(v.el), v.t[2] + v.dist * Math.cos(v.az) * Math.cos(v.el));
  camera.lookAt(target); camera.updateMatrixWorld();
}

export function sameView(a, b) {
  const p = (v) => [v.t[0] + v.dist * Math.sin(v.az) * Math.cos(v.el), v.t[1] + v.dist * Math.sin(v.el), v.t[2] + v.dist * Math.cos(v.az) * Math.cos(v.el)];
  const gap = (u, w) => Math.hypot(u[0] - w[0], u[1] - w[1], u[2] - w[2]);
  return gap(p(a), p(b)) < 0.004 * a.dist && gap(a.t, b.t) < 0.004 * a.dist;
}

// views: two or more keyframes; gaps: seconds between neighbours. Returns view(seconds), clamped to the ends.
export function makePath(views, gaps) {
  const n = views.length, T = [0];
  for (const g of gaps) T.push(T[T.length - 1] + g);
  const az = [views[0].az];
  for (let i = 1; i < n; i++) {               // turn the shorter way round
    const d = views[i].az - az[i - 1];
    az.push(az[i - 1] + d - 2 * Math.PI * Math.round(d / (2 * Math.PI)));
  }
  // the zoom runs on the logarithm of the distance, so it feels even near and far
  const tracks = [az, views.map((v) => v.el), views.map((v) => Math.log(v.dist)), ...[0, 1, 2].map((k) => views.map((v) => v.t[k]))].map((y) => {
    const s = gaps.map((g, i) => (y[i + 1] - y[i]) / g), m = new Array(n).fill(0);
    for (let i = 1; i < n - 1; i++) if (s[i - 1] * s[i] > 0) {      // monotone cubic slopes (Fritsch-Butland)
      const w1 = 2 * gaps[i] + gaps[i - 1], w2 = gaps[i] + 2 * gaps[i - 1];
      m[i] = (w1 + w2) / (w1 / s[i - 1] + w2 / s[i]);
    }
    return (i, u) => { const g = gaps[i], u2 = u * u, u3 = u2 * u;
      return (2 * u3 - 3 * u2 + 1) * y[i] + (u3 - 2 * u2 + u) * g * m[i] + (3 * u2 - 2 * u3) * y[i + 1] + (u3 - u2) * g * m[i + 1]; };
  });
  return (sec) => {
    const s = Math.max(0, Math.min(T[n - 1], sec));
    let i = 0; while (i < n - 2 && s >= T[i + 1]) i++;
    const u = (s - T[i]) / gaps[i], [a, e, d, x, y, z] = tracks.map((f) => f(i, u));
    return { az: a, el: e, dist: Math.exp(d), t: [x, y, z] };
  };
}

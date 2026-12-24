"""Fine-detail trainer for the nebulae made of splats (Crab, NGC 1514), on an NVIDIA GPU.

From the front the splats carry the photo exactly; their depths are coarser than the photo, so side views look smooth and streaky close up.
This moves every splat a little along its own line of sight, and shares the light of each photo pixel differently between the splats that lie behind one
another. Neither changes the front view. Side views are compared with the photo by a pretrained VGG-19 (texture statistics, in colour, at two zooms).
Depths may move at most --limit, and pay for moving, so the structure stays.

Run:   python splat_train.py --scene crab       or  --scene ngc1514       (defaults suit a 6 GB card such as an RTX 2060)
Stop:  Ctrl+C any time; it saves every 250 steps. Continue later with --resume.
Out:   out/<scene>/<scene>_trained.npz (send this back) and before/after previews."""
import os, json, time, argparse, numpy as np, torch, torch.nn.functional as F
from PIL import Image
ap = argparse.ArgumentParser(); A_ = ap.add_argument
A_("--scene", default="crab", help="crab or ngc1514"); A_("--steps", type=int, default=20000); A_("--hours", type=float, default=4.0); A_("--size", type=int, default=256, help="side-view crop in pixels (lower = less GPU memory)")
A_("--views", type=int, default=2); A_("--limit", type=float, default=0, help="furthest a splat may move, in photo widths (0 = 0.010 for the Crab, whose depths are measured; 0.020 for NGC 1514)")
A_("--lr", type=float, default=0.03); A_("--stay", type=float, default=0.02, help="cost of moving away from the measured depth"); A_("--min-angle", type=float, default=30)
A_("--focus", default="", help="for tests: az,el,cx,cy,spread - train only one patch, seen from about this direction"); A_("--resume", action="store_true"); A_("--data", default="data"); A_("--out", default="out"); A_("--vgg-weights", default=""); A_("--seed", type=int, default=5); A_("--photo-crops", type=int, default=60)
A_("--preview-every", type=int, default=250); A_("--save-every", type=int, default=250)
a = ap.parse_args(); H = os.path.dirname(os.path.abspath(__file__)); DD = os.path.join(H, a.data, a.scene); OUT = os.path.join(H, a.out, a.scene); a.limit = a.limit or {"crab": .010}.get(a.scene, .020); os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU (this will be slow)", flush=True)
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); t0 = time.time(); D = 4.6

# ---------- pretrained VGG-19, avg-pooled, taps relu1_1, 2_1, 3_1, 4_1 ----------
import torchvision
if a.vgg_weights:
    from safetensors.torch import load_file
    net = torchvision.models.vgg19(); net.features.load_state_dict({k[9:]: v for k, v in load_file(a.vgg_weights).items() if k.startswith("features.")})
else: net = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1)
vgg = net.features[:21].to(dev).eval(); del net
for i, m in enumerate(vgg):
    if isinstance(m, torch.nn.MaxPool2d): vgg[i] = torch.nn.AvgPool2d(2)
for q in vgg.parameters(): q.requires_grad_(False)
MEAN = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)
def grams(x, w):                                    # x (1,3,H,W); w (1,1,H,W) weights
    x = (x - MEAN) / STD; o = []
    for i, m in enumerate(vgg):
        x = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), m.weight, m.bias) if isinstance(m, torch.nn.Conv2d) else m(x)
        if i in (1, 6, 11, 20):
            ww = F.interpolate(w, size=x.shape[-2:], mode="area"); f = x.flatten(2)[0]; ww = ww.flatten(); o.append((f * ww) @ f.T / ww.sum().clamp_min(1e-6))
    return o
def gauss(x, s):
    r = int(3 * s); t = torch.arange(-r, r + 1, device=dev, dtype=torch.float32); k = torch.exp(-.5 * (t / s) ** 2); k = k / k.sum(); C = x.shape[1]
    x = F.pad(x, (r, r, r, r), mode="reflect"); return F.conv2d(F.conv2d(x, k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C), k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)
HP = 20
def look(L):                                        # light (1,3,H,W) -> local contrast in colour; the absolute strength is kept, so crispness is compared too
    l = torch.log(L + .06); return .5 + GAIN * (l - gauss(l, HP))

# ---------- the splats and the glow behind them ----------
mk = torch.tensor(np.asarray(Image.open(os.path.join(DD, "target_mask.png")).convert("L")), device=dev)[None, None].float() / 255; W = mk.shape[-1]; PPU = [W, W // 2]; S = a.size; GAIN = 1.
sp = np.load(os.path.join(DD, "train.npz")); A = torch.tensor(sp["A"].astype(np.float32), device=dev); meta = json.load(open(os.path.join(DD, "meta.json"))); assert int(sp["W"]) == W
OFF, CAP = float(sp["off"]), float(sp["cap"]); PSR = torch.tensor(meta["PSR"], device=dev, dtype=torch.float32)
X, Y, Z0, SG, COL0, SX, SY, TH = A[:, 0], A[:, 1], A[:, 2], A[:, 3] / W, A[:, 4:7], A[:, 7], A[:, 8], A[:, 9]
U, Vv = (X + OFF) / W - PSR[0], PSR[1] - (Y + OFF) / W                # position in the photo from the centre (right, up)
lst = torch.tensor(sp["lst"].astype(np.int64), device=dev); fit = (lst >= 0).float(); wall = lst.clamp(min=0); NW = int(lst.max()) + 1
# splats of one photo pixel (same kind, same place, different depth) share that pixel's light
kind = (wall >= NW // 2).long(); key = kind * W * W + Y.round().long().clamp(0, W - 1) * W + X.round().long().clamp(0, W - 1); key = torch.where(lst >= 0, key, 2 * W * W + torch.arange(len(A), device=dev))
_, grp = torch.unique(key, return_inverse=True); NG = int(grp.max()) + 1; del key; LUM = COL0.sum(1).clamp_min(1e-9); GL0 = torch.zeros(NG, device=dev).index_add(0, grp, LUM)
def atlas(f, N, NZ, ch):
    q = np.asarray(Image.open(os.path.join(DD, f)).convert("RGB" if ch == 3 else "L")).reshape(-1, 16 * N, ch); o = np.zeros((ch, NZ, N, N), np.float32)
    for z in range(NZ): o[:, z] = q[(z >> 4) * N:(z >> 4) * N + N, (z & 15) * N:(z & 15) * N + N].transpose(2, 0, 1)
    return o / 255
RGB = bool(meta.get("rgb")); EM = torch.tensor(atlas("emis.png", meta["N"], meta["NZ"], 3 if RGB else 1) ** 2 * meta["EM"], device=dev)[None]      # the soft glow: a volume
GL = None if RGB else torch.tensor(np.asarray(Image.open(os.path.join(DD, "glow.png")).convert("RGB")).astype(np.float32) / 255, device=dev).permute(2, 0, 1)[None] ** 2 * meta["GM"]

# ---------- what is trained: per splat a depth shift, a share of its pixel's light and how far it stretches along the depth (less = crisper); plus smooth maps of the first
# two for each sheet, so that neighbours can move together ----------
W2 = W // 2; LEV = [1, 2, 4, 8]; ck = os.path.join(OUT, "checkpoint.pt"); it0 = 0
MAPS = [torch.zeros(1, 2 * NW, W2 // s, W2 // s, device=dev, requires_grad=True) for s in LEV]; PS = torch.zeros(3, len(A), device=dev, requires_grad=True)
opt = torch.optim.Adam([{"params": MAPS}, {"params": [PS]}], lr=a.lr, betas=(.9, .99))
if a.resume and os.path.exists(ck):
    st = torch.load(ck, map_location=dev)
    with torch.no_grad():
        for p, q in zip(MAPS + [PS], st["p"]): p.copy_(q)
    opt.load_state_dict(st["opt"]); it0 = st["it"] + 1; print("resumed at step", it0, flush=True)
IX, IY = ((X + .5) / 2 - .5).round().long().clamp(0, W2 - 1), ((Y + .5) / 2 - .5).round().long().clamp(0, W2 - 1); RX, RY = X - (IX * 2 + .5), Y - (IY * 2 + .5)
def state():
    """everything trained, for all splats: depth shift, slopes, light"""
    m = MAPS[0]
    for q in MAPS[1:]: m = m + F.interpolate(q, size=(W2, W2), mode="bilinear", align_corners=False)
    m = m[0]; d = m[:NW]; gx = F.pad((d[:, :, 2:] - d[:, :, :-2]) / 4, (1, 1)); gy = F.pad((d[:, 2:] - d[:, :-2]) / 4, (0, 0, 1, 1)); j = (wall * W2 + IY) * W2 + IX; pk = lambda f: f.reshape(-1)[j]
    # neighbours mostly move together (maps); alone, a splat may move only a pixel or two, or threads would fall apart into dots
    a_, b_ = pk(gx), pk(gy); v = (pk(d) + a_ * RX + b_ * RY) * .25; th = torch.tanh(v); dz = (a.limit * th + .0008 * torch.tanh(PS[0] * .25)) * fit; sl = a.limit * (1 - th * th) * .25 * W * fit
    t = torch.sigmoid(2.5 + PS[2] * fit) / torch.sigmoid(torch.tensor(2.5)); tt = .75 + .25 * t; cap = lambda s: CAP * torch.tanh(s / CAP)
    e = torch.exp((.9 * torch.tanh(pk(m[NW:]) * .5) + .25 * torch.tanh(PS[1] * .5)) * fit); gain = e * (GL0 / torch.zeros(NG, device=dev).index_add(0, grp, LUM * e))[grp]
    return dz, cap(SX + sl * a_) * tt, cap(SY + sl * b_) * tt, gain, TH * t
def world(i, z): k = (D - z) / D; return torch.stack([U[i] * k, Vv[i] * k, z], -1)

def axes(az, el):
    d = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)]); r = np.cross([0, 1, 0], d); r /= np.linalg.norm(r); u = np.cross(d, r); return [torch.tensor(v, device=dev, dtype=torch.float32) for v in (r, u, d)]
from torch.utils.checkpoint import checkpoint
CELLS = 6_000_000                                     # pixels stamped at once (lower = less GPU memory)
def stamp(px, py, qa, qb, qc, det, amp, col, RX_, RY_, S_):
    """adds up a batch of splats, each evaluated on a small window around its centre"""
    ox = torch.arange(-RX_, RX_ + 1, device=dev).repeat(2 * RY_ + 1); oy = torch.arange(-RY_, RY_ + 1, device=dev).repeat_interleave(2 * RX_ + 1)
    gx, gy = px.detach().round()[:, None] + ox, py.detach().round()[:, None] + oy; dx, dy = gx - px[:, None], gy - py[:, None]
    w = amp[:, None] * torch.exp(-.5 * (qc[:, None] * dx * dx - 2 * qb[:, None] * dx * dy + qa[:, None] * dy * dy) / det[:, None])
    k = torch.nonzero(((gx >= 0) & (gx < S_) & (gy >= 0) & (gy < S_)).reshape(-1))[:, 0]; w = w.reshape(-1)[k]; at = (gy * S_ + gx).reshape(-1)[k].long(); sp_ = k // len(ox)
    return torch.stack([torch.zeros(S_ * S_, device=dev).index_add(0, at, w * col[sp_, c]) for c in range(3)], -1)
def render(cam, cx, cy, P, S_, st, chunk=0, flat=False):
    """light (1,3,S,S) seen from far away along cam, P pixels per photo width, centred on (cx, cy); flat: exactly the photo's own view"""
    r, u, d = cam
    with torch.no_grad(): p = torch.stack([U, Vv, Z0], -1) if flat else world(slice(None), Z0); m = 24 + a.limit * P; i = torch.nonzero(((p @ r - cx).abs() * P < S_ / 2 + m) & ((p @ u - cy).abs() * P < S_ / 2 + m))[:, 0]; del p
    img = torch.zeros(S_ * S_, 3, device=dev)
    for i in (i.split(chunk) if chunk else [i]):
        if st: z, sx, sy, col = Z0[i] + st[0][i], st[1][i], st[2][i], COL0[i] * st[3][i][:, None]; th = st[4][i]
        else: z, sx, sy, col = Z0[i], SX[i], SY[i], COL0[i]; th = TH[i]
        p = torch.stack([U[i], Vv[i], z], -1) if flat else world(i, z); k = torch.ones_like(z) if flat else (D - z) / D; ray = torch.stack([0 * z, 0 * z, 1 + 0 * z], -1) if flat else torch.stack([-U[i] / D, -Vv[i] / D, torch.ones_like(z)], -1); s = SG[i] * P; pr = lambda v: torch.stack([v @ r, -(v @ u)], -1)
        ry = pr(ray); ex = torch.stack([k * r[0], -k * u[0]], -1); ey = torch.stack([-k * r[1], k * u[1]], -1)
        A1, B1, C1 = s[:, None] * (ex + sx[:, None] * ry), s[:, None] * (ey + sy[:, None] * ry), (th * P)[:, None] * ry
        qa, qb, qc = [A1[:, m_] * A1[:, n_] + B1[:, m_] * B1[:, n_] + C1[:, m_] * C1[:, n_] + e for m_, n_, e in ((0, 0, .09), (0, 1, 0.), (1, 1, .09))]
        det = (qa * qc - qb * qb).clamp_min(1e-5); amp = .3248 * (s * k) ** 2 / det.sqrt(); px = (p @ r - cx) * P + S_ / 2 - .5; py = S_ / 2 - .5 - (p @ u - cy) * P
        with torch.no_grad(): bn = lambda q: torch.bucketize(2.7 * q.sqrt(), torch.tensor([3., 6., 12.], device=dev)); box = bn(qa) * 4 + bn(qc)      # stretched splats get a long, narrow window
        for bx_ in torch.unique(box).tolist():
            RX_, RY_ = [(3, 6, 12, 26)[q] for q in (bx_ // 4, bx_ % 4)]
            for j in torch.nonzero(box == bx_)[:, 0].split(max(1, CELLS // ((2 * RX_ + 1) * (2 * RY_ + 1)))):
                v = (px[j], py[j], qa[j], qb[j], qc[j], det[j], amp[j], col[j]); img = img + (checkpoint(stamp, *v, RX_, RY_, S_, use_reentrant=False) if st else stamp(*v, RX_, RY_, S_))
    img = img.T.reshape(1, 3, S_, S_)
    with torch.no_grad():                             # the soft glow, small
        B = 4 if RGB else 8; n = S_ // B; q = (torch.arange(n, device=dev) + .5) * B / P; nt = 220 if RGB else 110; t = (torch.arange(nt, device=dev) + .5) / nt * 1.7 - .85
        Q = (cx - S_ / 2 / P + q).view(1, 1, n, 1) * r + (cy + S_ / 2 / P - q).view(1, n, 1, 1) * u + t.view(nt, 1, 1, 1) * d; k = 1. if flat else D / (D - Q[..., 2])
        uv = torch.stack([PSR[0] + Q[..., 0] * k, PSR[1] - Q[..., 1] * k], -1) * 2 - 1; zz = (Q[..., 2] - meta["Z0"]) / (meta["Z1"] - meta["Z0"]) * 2 - 1
        e = F.grid_sample(EM, torch.cat([uv, zz[..., None]], -1)[None], align_corners=False)[0]; g = 1. if RGB else F.grid_sample(GL, uv.reshape(1, nt * n, n, 2), align_corners=False)[0].reshape(3, nt, n, n)
        bg = F.interpolate(((e * g).sum(1) * 1.7 / nt)[None], size=(S_, S_), mode="bilinear", align_corners=False)
    return img + bg

# ---------- the photo, as the viewer shows it from the front: Hubble's and Webb's pixel grain is not in the splats, so it is not copied into the gas ----------
with torch.no_grad():
    Lp = torch.zeros(1, 3, W, W, device=dev); front = axes(0., 0.); B_ = 480
    for y in range(0, W, B_):
        for x in range(0, W, B_):
            q = render(front, (x + B_ / 2) / W - float(PSR[0]), float(PSR[1]) - (y + B_ / 2) / W, W, B_, None, 0, True); h, w = min(B_, W - y), min(B_, W - x); Lp[..., y:y + h, x:x + w] = q[..., :h, :w]
    Image.fromarray(((1 - torch.exp(-Lp[0])).permute(1, 2, 0) * 255).byte().cpu().numpy()).save(os.path.join(OUT, "photo_target.jpg"), quality=93)
    GAIN = .2 / (look(Lp) - .5)[mk.expand(-1, 3, -1, -1) * (Lp > .1) > .9].std().item(); TG = []
    for z in (0, 1):
        L = Lp if z == 0 else F.avg_pool2d(Lp, 2); m = mk if z == 0 else F.avg_pool2d(mk, 2); g = None; n = 0
        for _ in range(4000):
            y, x = rng.integers(0, L.shape[-2] - S), rng.integers(0, L.shape[-1] - S); c = L[..., y:y + S, x:x + S]
            if m[..., y:y + S, x:x + S].mean() < .97 or c.mean() < .10: continue
            o = grams(look(c), torch.ones(1, 1, S, S, device=dev)); g = o if g is None else [p + q for p, q in zip(g, o)]; n += 1
            if n >= a.photo_crops: break
        TG.append([q / n for q in g])
print(f"photo statistics ready ({time.time() - t0:.0f} s), contrast gain {GAIN:.2f}", flush=True)
def pick():
    if a.focus:
        az, el, cx, cy, sp_ = [float(q) for q in a.focus.split(",")]; n = rng.uniform(-1, 1, 4); return axes(np.radians(az + 6 * n[0]), np.radians(el + 6 * n[1])), cx + sp_ * n[2], cy + sp_ * n[3], int(rng.random() < .25)
    az = np.radians(rng.uniform(a.min_angle, 90)) * rng.choice([-1, 1]) + (np.pi if rng.random() < .3 else 0); el = np.radians(rng.uniform(-60, 60) if rng.random() < .3 else rng.uniform(-20, 20)); cam = axes(az, el); z = int(rng.random() < .35)
    j = int(rng.integers(len(A))); q = world(torch.tensor([j], device=dev), Z0[j:j + 1])[0]      # centre on a random splat, so the empty surroundings are left out
    return cam, float(q @ cam[0]) * .92, float(q @ cam[1]) * .92, z
def preview(it):
    with torch.no_grad():
        o = []; s_ = state()
        for az, el, cx, cy in ([[float(q) for q in a.focus.split(',')[:4]]] if a.focus else ((60, 10, .02, .02), (-90, 0, .1, -.1))):
            cam = axes(np.radians(az), np.radians(el)); o.append([(1 - torch.exp(-render(cam, cx, cy, W, 640 if not a.focus else 400, t, 60000)))[0] for t in (None, s_)])
        g = torch.cat([torch.cat(r_, 2) for r_ in o], 1); Image.fromarray((g.permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()).save(os.path.join(OUT, f"preview_{it:05d}.jpg"), quality=93)
def save(it):
    with torch.no_grad():
        dz, sx, sy, gain, th = [q.cpu().numpy() for q in state()]
    np.savez_compressed(os.path.join(OUT, f"{a.scene}_trained.npz"), dz=np.round(dz * 1e5).astype(np.int16), sx=sx.astype(np.float16), sy=sy.astype(np.float16), gain=gain.astype(np.float16), th=th.astype(np.float16), step=it, n=len(A))
    torch.save({"p": [q.detach() for q in MAPS + [PS]], "opt": opt.state_dict(), "it": it}, ck + ".tmp"); os.replace(ck + ".tmp", ck); print("saved step", it, flush=True)

print(f"{len(A)} splats; training from step {it0}. Previews: left = before, right = after", flush=True); tl = time.time(); it = it0; hist = []
try:
    for it in range(it0, a.steps):
        for g_ in opt.param_groups: g_["lr"] = a.lr * min(1, (it + 1) / 50) * (.2 if max(it / a.steps, (time.time() - t0) / (a.hours * 3600)) > .85 else 1)      # small steps at the end, to settle
        opt.zero_grad(); Ls = 0.; st = state(); leaf = [q.detach().requires_grad_(True) for q in st]      # the views' gradients meet here, then go to the maps once
        for _ in range(a.views):
            for _ in range(20):
                cam, cx, cy, z = pick(); L = render(cam, cx, cy, PPU[z], S, leaf)
                if L.detach().mean() > .10: break
            wt = ((L.detach().mean(1, keepdim=True) - .03) / .05).clamp(0, 1); go = grams(look(L), gauss(wt, 4))
            l = sum(((x - y) ** 2).sum() / (y ** 2).sum() for x, y in zip(go, TG[z])); (l / a.views).backward(); Ls += l.item() / a.views; del L, go, l
        M_ = ((leaf[0].detach() * fit) ** 2).sum().item() / fit.sum().item(); torch.autograd.backward(st, [q.grad + (2 * a.stay * q.detach() / a.limit ** 2 / len(A) if m_ == 0 else 0) for m_, q in enumerate(leaf)])
        opt.step(); hist.append(Ls)
        if it == it0 and dev.type == "cuda": print(f"GPU memory at peak: {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB of {torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.1f} GB", flush=True)
        if it == it0 and dev.type == 'cpu': import resource; print('memory at peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1), 'GB', round(time.time() - tl, 1), 's')
        if it % 20 == 0:
            per = (time.time() - tl) / (it - it0 + 1); print(f"step {it:5d}  texture mismatch {np.mean(hist[-20:]):.4f}  typical move {M_ ** .5:.4f}   {per:.2f} s/step, ~{min((a.steps - it) * per, a.hours * 3600 - (time.time() - t0)) / 3600:.1f} h left", flush=True)
        if it % a.preview_every == 0: preview(it)
        if (it + 1) % a.save_every == 0: save(it)
        if time.time() - t0 > a.hours * 3600: print("time limit reached", flush=True); break
except KeyboardInterrupt: print("stopped by Ctrl+C", flush=True)
except torch.cuda.OutOfMemoryError:
    print("\nThe GPU ran out of memory. Try again with  --size 192  (or 128).", flush=True)
    if it == it0: raise SystemExit(1)
save(it); preview(it); print(f"done in {(time.time() - t0) / 60:.0f} min. Send back {os.path.join(OUT, f'{a.scene}_trained.npz')}")

"""Train the exit-wave U-Net: python train.py DATA OUT [--hours H] [--bs B] [--init CKPT] ..."""
import argparse, json, math, os, queue, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from model import LensLayer, Surrogate, PX

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--hours", type=float, default=3); ap.add_argument("--bs", type=int, default=12)
ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--init"); ap.add_argument("--ch", type=int, nargs="*", default=[48, 96, 192, 384])
ap.add_argument("--wring", type=float, default=1.0); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--chunk", type=float, default=1e9, help="minutes per job; the state is saved and the next job goes on")
a = ap.parse_args()
START = time.time(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); state = out / "state.pt"
if (out / "done").exists(): raise SystemExit("finished before")
dev = "cuda"; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = True
CRY = ("Si_wedge", "SrTiO3", "Si_bicrystal"); GRAIN = ("HEA", "steel", "Si3N4"); EASY = ("aSiN", "aC", "metallic", "nanotubes", "needles")

files = [f for f in sorted(Path(a.data).glob("*.npz")) if not f.name.startswith(CRY + GRAIN)]   # crystals: beamnet.py; grains: the base wave
if a.limit: files = files[::max(1, len(files) // a.limit)]
t0 = time.time()
def load(f):
    z = np.load(f); return f.stem, {k: z[k] for k in ("x", "mask", "y", "img")}, float(z["df"])
with ThreadPoolExecutor(16) as ex: D = list(ex.map(load, files))
tr, va = [], []
for q, (n, z, df) in enumerate(D):
    last = int(n[-4:]); (va if last % 25 == 7 else tr).extend((q, p) for p in range(len(z["x"])))
w = np.array([0.5 if D[q][0].startswith(EASY) else 1.0 for q, _ in tr]); w /= w.sum()
print("frames %d, patches train %d val %d, loaded in %.0f s, %.0f GB" % (len(D), len(tr), len(va), time.time() - t0, sum(v.nbytes for _, z, _ in D for v in z.values()) / 1e9), flush=True)

def batch(ids):
    g = lambda k: torch.from_numpy(np.stack([D[q][1][k][p] for q, p in ids])).pin_memory()
    return g("x"), g("mask"), g("y"), g("img"), torch.tensor([D[q][2] for q, _ in ids]), ids
Q = queue.Queue(12)
def feeder(s):
    r = np.random.default_rng([1000 + s, int(time.time())])
    while True: Q.put(batch([tr[i] for i in r.choice(len(tr), a.bs, p=w)]))
for s in range(6): threading.Thread(target=feeder, args=(s,), daemon=True).start()
def to(b): return [v.to(dev, non_blocking=True).float() for v in b[:5]]

def dihedral(x, k):
    """One of the 8 symmetries of the square; channels 7, 8 are a vector (x, y)."""
    if k & 4: x = x.transpose(2, 3)
    if k & 1: x = x.flip(3)
    if k & 2: x = x.flip(2)
    return x
def inverse(x, k):
    if k & 2: x = x.flip(2)
    if k & 1: x = x.flip(3)
    if k & 4: x = x.transpose(2, 3)
    return x
def aug_input(x, k):
    x = dihedral(x, k).clone(); u, v = x[:, 7].clone(), x[:, 8].clone()
    if k & 4: u, v = v, u
    x[:, 7], x[:, 8] = (-u if k & 1 else u), (-v if k & 2 else v)
    return x

RING = {}
def rings(n):
    if n not in RING:
        f = np.fft.fftfreq(n); k = np.hypot(*np.meshgrid(f, f))[:, :n // 2 + 1]; m = n // 4; i = np.floor(k / 0.5 * m).astype(int).ravel(); wt = np.full((n, n // 2 + 1), 2.0); wt[:, 0] = wt[:, -1] = 1
        h = np.hanning(n); RING[n] = (torch.tensor(np.where(i < m, i, m), device=dev), torch.tensor(wt.ravel(), device=dev, dtype=torch.float32), torch.tensor(np.outer(h, h), device=dev, dtype=torch.float32), m)
    return RING[n]
def ring_stats(p, t):
    n = p.shape[-1]; i, wt, h, m = rings(n); q = lambda v: torch.fft.rfft2((v - v.mean((-1, -2), keepdim=True)) * h).flatten(1)
    A, B = q(p), q(t); s = lambda v: torch.zeros(len(p), m + 1, device=dev).index_add_(1, i, v * wt)[:, :m]
    return s((A * B.conj()).real), s(A.abs() ** 2), s(B.abs() ** 2)
def ring_loss(p, t):
    n, a_, b_ = ring_stats(p, t); e = 1e-9 * p.shape[-1] ** 2
    return (1 - n / torch.sqrt((a_ + e) * (b_ + e))).mean(1), (torch.log(a_ + e) - torch.log(b_ + e)).abs().mean(1)
def tiles(v, o): return torch.cat([v[:, o[0] + r:o[0] + r + 128, o[1] + c:o[1] + c + 128] for r in (0, 96) for c in (0, 96)])

lens, net = LensLayer().to(dev), Surrogate(ch=tuple(a.ch)).to(dev).to(memory_format=torch.channels_last)
if a.init: net.load_state_dict(torch.load(a.init, map_location=dev)["ema"])
ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
print("parameters %.1f M on %s" % (sum(p.numel() for p in net.parameters()) / 1e6, torch.cuda.get_device_name()), flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3, betas=(0.9, 0.99))
fwd = torch.compile(net.net) if os.environ.get("COMPILE", "1") == "1" else net.net
from model import base_wave
def run(x, m, k=0):
    with torch.autocast("cuda", dtype=torch.bfloat16): d = fwd(aug_input(x, k).contiguous(memory_format=torch.channels_last))
    return base_wave(x) + m[:, None] / 255 * inverse(d.float(), k)

@torch.no_grad()
def validate(step):
    keep = {k: v.detach().clone() for k, v in net.state_dict().items()}; net.load_state_dict(ema); net.eval(); R = {}
    for i in range(0, len(va), a.bs):
        b = batch(va[i:i + a.bs]); x, m, y, im, df = to(b)
        if len(x) < a.bs: pad = a.bs - len(x); x, m = torch.cat([x, x[:1].expand(pad, -1, -1, -1)]), torch.cat([m, m[:1].expand(pad, -1, -1)])
        o = run(x, m)[:len(df)]; p, q = lens(o, df), lens(base_wave(x[:len(df)]), df); L = []
        for v in (q, p):
            n, aa, bb = ring_stats(v, im); f = n / torch.sqrt(aa * bb + 1e-20); s = F.avg_pool1d(f[:, None], 3, 1, 1)[:, 0] < 0.5
            first = torch.where(s.any(1), s.float().argmax(1), torch.tensor(f.shape[1] - 1, device=dev)); L += [(v - im).flatten(1).std(1) / im.flatten(1).std(1), (first + .5) / f.shape[1] * .5 / PX, (torch.log(aa + 1e-12) - torch.log(bb + 1e-12)).abs().mean(1)]
        for j, (d, _) in enumerate(b[5]): R.setdefault(D[d][0][:-5], []).append([float(v[j]) for v in L])
    net.load_state_dict(keep); net.train(); txt = []
    for s, v in sorted(R.items()): v = np.mean(v, 0); txt.append("   %-24s rel. rms %.3f > %.3f   k(FRC 0.5) %.2f > %.2f   |dlogP| %.3f > %.3f" % (s, v[0], v[3], v[1], v[4], v[2], v[5]))
    print("validation at step %d\n%s" % (step, "\n".join(txt)), flush=True)

step, t1, hist, T, nextval, before = 0, time.time(), [], a.hours * 3600, 900, 0.0
if state.exists():
    c = torch.load(state, map_location=dev); net.load_state_dict(c["net"]); ema = c["ema"]; opt.load_state_dict(c["opt"]); step, before, nextval = c["step"], c["elapsed"], c["nextval"]; rng = np.random.default_rng(a.seed + step); t1 -= before
    print("resumed at step %d, %.2f h" % (step, before / 3600), flush=True)
def save(): torch.save(dict(net=net.state_dict(), ema=ema, opt=opt.state_dict(), step=step, elapsed=time.time() - t1, nextval=nextval), state.with_suffix(".tmp")); os.replace(state.with_suffix(".tmp"), state)
net.train()
while True:
    el = (time.time() - t1) / T
    if el >= 1: break
    if time.time() - START > a.chunk * 60: save(); print("chunk ends at step %d" % step, flush=True); os._exit(0)
    lr = a.lr * min(1, (step + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * el)))
    for g in opt.param_groups: g["lr"] = lr
    x, m, y, im, df = to(Q.get()); o = run(x, m, int(rng.integers(8))); p = lens(o, df)
    sd = im.flatten(1).std(1) + 0.02; l_img = ((p - im).abs().mean((1, 2)) / sd)
    s = slice(47, 561); e = (o - y)[:, :, s, s].abs(); l_wav = (e[:, 0] + e[:, 1] + e[:, 2]).mean((1, 2)) / (y[:, :2, s, s].flatten(2).std(2).mean(1) + 0.02)
    r1, p1 = ring_loss(p, im); c = rng.integers(0, 33, 2); r2, p2 = ring_loss(tiles(p, c), tiles(im, c)); r2, p2 = r2.view(4, -1).mean(0), p2.view(4, -1).mean(0)
    loss = (l_img + 0.5 * l_wav + a.wring * (0.5 * r1 + 0.5 * r2) + 0.15 * (p1 + p2)).mean()
    opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    if torch.isfinite(gn): opt.step()
    step += 1; dk = min(0.999, (step + 1) / (step + 20))
    with torch.no_grad():
        for k, v in net.state_dict().items(): ema[k].lerp_(v, 1 - dk) if v.is_floating_point() else ema[k].copy_(v)
    hist.append(torch.stack([loss.detach(), l_img.mean().detach(), l_wav.mean().detach(), r1.mean().detach(), p1.mean().detach()]))
    if step % 200 == 0:
        h = torch.stack(hist[-200:]).mean(0).tolist(); print("step %6d  %.2f h  lr %.1e  loss %.4f  image %.4f  wave %.4f  ring %.4f  power %.4f  |g| %.2f  %.1f it/s  mem %.0f GB" % (step, (time.time() - t1) / 3600, lr, *h, gn, step / (time.time() - t1), torch.cuda.max_memory_allocated() / 1e9), flush=True)
    if time.time() - t1 > nextval:
        validate(step); torch.save(dict(ema=ema, ch=a.ch, step=step), out / "last.pt"); nextval = time.time() - t1 + max(900, T / 12)
validate(step); torch.save(dict(ema=ema, ch=a.ch, step=step), out / "last.pt"); (out / "done").touch(); print("done", step, flush=True); os._exit(0)

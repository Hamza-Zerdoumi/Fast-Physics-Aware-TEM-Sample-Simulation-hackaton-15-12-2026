"""Physics first, network second: the U-Net corrects the physics exit wave of particles and films (film texture from the
mesoscale wave, no seed). Crystals and grains: physics alone. A zero correction gives exactly the physics image."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlm3 import hrtem_desc as hd  # noqa: E402
import hkgen as G  # noqa: E402
import nnfeat as N  # noqa: E402
import resbase  # noqa: E402
from model import ResLens, Surrogate  # noqa: E402

CKPT = os.environ.get("HK_RES", str(Path(__file__).resolve().parent / "unet_res.pt"))
PAD = 16                                                                    # overlap over which the corrections are blended
PHYSICS = ("Si_wedge_dislocations", "SrTiO3_ion_milled", "Si_bicrystal_glued", "HEA_film", "Si3N4_ceramic_IGF", "steel_P_segregation")
_M = {}


def network():
    if not _M:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        c = torch.load(CKPT, map_location=dev)
        net = Surrogate(fast=c.get("fast", False), cin=c["cin"], ch=tuple(c["ch"])).to(dev).eval()
        net.load_state_dict(c["ema"])
        _M.update(net=net.to(memory_format=torch.channels_last), lens=ResLens(pad=PAD).to(dev), dev=dev, use=c.get("use"), film=c.get("film", "old"))
    return _M["net"], _M["lens"], _M["dev"]


def channels(q, desc, i0, j0):
    """The inputs of the network besides the physics wave: all of them, or only the film thickness (channel 9), which is cheap."""
    if _M["use"] != [9]:
        x = N.features(desc, i0, j0)[0]
        return x if _M["use"] is None else x[_M["use"]]
    from tem_twin3.multiscale.context import RenderContext
    from tem_twin3.multiscale.wave import Window
    f, kv = q.film, float(desc["optics"]["kv"])
    ctx = RenderContext(q.optics, hd.patch_centre(desc, i0, j0, N.PATCH), Window(0.0, 0.0, N.NW, N.D0), hd.PX_NM, "meso", (0.0, 0.0), seed=q.sp.seed)
    if f.geom is not None:
        t = f.geom.combine(*ctx.field(f.geom.parts, f.geom.edge_scale(), key="film"), N.D0)
    else:
        t = ctx.field(lambda X, Y: f.thickness_fn(X, Y, N.D0), f.scale, key="film")
    dmu = f.mat.mu_per_nm(kv, min(120.0, q.optics["lam_nm"] * 0.5 / N.D * 1e3)) - f.mat.mu_per_nm(kv, 120.0)
    return (5 * dmu * np.clip(t, 0, None)).astype(np.float32)[None]


@torch.no_grad()
def generate(desc):
    G.TEXTURE, G.TILE = "meso", 64.0
    if desc["sample"] in PHYSICS:
        return G.generate(desc)
    net, lens, dev = network()
    G.FILM = _M["film"]
    q, n, p = resbase.Field(desc), desc["frame"]["n"], N.PATCH
    base, fix, wsum = np.zeros((n, n)), np.zeros((n + 2 * PAD,) * 2), np.zeros((n + 2 * PAD,) * 2)
    r = np.clip((np.arange(p + 2 * PAD) + 0.5) / (2 * PAD), 0, 1)
    w = np.minimum(r, r[::-1])
    w = w[:, None] * w[None, :]
    df = torch.full((1,), float(desc["optics"]["defocus_nm"]), device=dev)
    for a in range(0, n, 2 * p):
        for b in range(0, n, 2 * p):
            meso = q.meso(a + p, b + p)                                     # one mesoscale window for four patches
            ij = ((a, b), (a, b + p), (a + p, b), (a + p, b + p))
            B, x = [], []
            for i, j in ij:
                psi, inc = q.wave(i, j, meso)
                B.append(np.stack([psi.real, psi.imag, inc]).astype(np.float32))
                x.append(channels(q, desc, i, j))
            B, x = torch.from_numpy(np.stack(B)).to(dev), torch.from_numpy(np.stack(x)).to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                d = net.net(torch.cat([x, lens.down(B)], 1).contiguous(memory_format=torch.channels_last)).float()
            o = df.expand(4)
            for (i, j), I0, I1 in zip(ij, lens(torch.zeros_like(d), B, o).cpu().numpy(), lens(d, B, o).cpu().numpy()):
                base[i:i + p, j:j + p] = I0[PAD:-PAD, PAD:-PAD]
                s = (slice(i, i + p + 2 * PAD), slice(j, j + p + 2 * PAD))
                fix[s] += w * (I1 - I0)
                wsum[s] += w
    c = slice(PAD, PAD + n)
    out = base + fix[c, c] / wsum[c, c]
    return (out + G.DITHER * np.random.default_rng(0).standard_normal(out.shape)).astype(np.float32)

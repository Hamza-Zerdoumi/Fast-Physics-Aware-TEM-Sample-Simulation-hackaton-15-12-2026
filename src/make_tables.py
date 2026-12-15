"""Offline part of the zone-axis crystals of the 17 specimens: scattering matrix of one period along the beam.

In the basis of the beams of the projected lattice, U(tilt) = product over the planes of a period of (free flight with the
tilt's phase) x (plane phase grating). Stored, with the tilt's mean phase taken out (D_l, D_r: diagonal): U(0) and its
dependence on the two tilts to second order, U(tilt) = D_l (U0 + tx Ux + ty Uy + ...) D_r. The generator combines these matrices
for the tilts it needs and applies the result repeatedly to the incident beam; it propagates nothing through atoms."""
import sys
import numpy as np
from mlm3 import hrtem_desc  # puts the twin on the path
import hkphys as P
from tem_twin3 import multiscale as ms
from tem_twin3.atomistic import SliceCell
from tem_twin3.crystal import fe, sigma_per_VA, wavelength_A

KV, STEP = 300.0, 7e-3
lam, out = wavelength_A(KV) / 10, {}
for mat, zone in (("SrTiO3", (0, 0, 1)), ("Si", (1, 1, 0)), ("Si", (0, 0, 1))):
    sc = SliceCell(ms.material(mat).structure, list(zone))
    n1, n2 = sc.grid(0.1)
    q = np.linalg.norm(sc.q, axis=1)
    kmax = (2 / 3) * min(n1 // 2 * q[0], n2 // 2 * q[1]) * 10
    h = np.stack(np.meshgrid(np.arange(-n1 // 2 + 1, n1 // 2), np.arange(-n2 // 2 + 1, n2 // 2)), -1).reshape(-1, 2)
    g = h @ sc.q * 10
    kp = np.hypot(g[:, 0], g[:, 1])
    o = np.argsort(kp, kind="stable")
    o = o[kp[o] <= kmax]
    h, g, kp = h[o], g[o], kp[o]
    T = np.fft.fft2(np.exp(1j * sigma_per_VA(KV) * sc.slice_potentials(n1, n2))) / (n1 * n2)
    i, j = (h[:, None, 0] - h[None, :, 0]) % n1, (h[:, None, 1] - h[None, :, 1]) % n2
    planes = [t[i, j] for t in T]
    dz, L = sc.dz / 10, sc.L / 10
    which = np.minimum((sc.pos[:, 2] / sc.dz).astype(int), sc.nslice - 1)
    w = np.array([sc.occ[a] * float(fe(sc.el[a], 0.0)) for a in range(len(which))])
    f = float(np.sum(w * which) / np.sum(w) / sc.nslice)                    # mean depth of the planes (fraction of a period)

    def R(th):
        U = np.eye(len(g), dtype=complex)
        F = np.exp(-1j * np.pi * lam * dz * kp ** 2 + 2j * np.pi * dz * (g @ th))
        for M in planes:
            U = F[:, None] * (M @ U)
        a = 2j * np.pi * L * (g @ th)
        return np.exp(-(1 - f) * a)[:, None] * U * np.exp(-f * a)[None, :]
    U0 = R(np.zeros(2))
    e1, e2 = np.eye(2) * STEP
    p1, m1, p2, m2 = R(e1), R(-e1), R(e2), R(-e2)
    Ux, Uy = (p1 - m1) / (2 * STEP), (p2 - m2) / (2 * STEP)
    Uxx, Uyy = (p1 + m1 - 2 * U0) / (2 * STEP ** 2), (p2 + m2 - 2 * U0) / (2 * STEP ** 2)
    Uxy = (R(e1 + e2) + R(-e1 - e2) - R(e1 - e2) - R(e2 - e1)) / (4 * STEP ** 2)
    quad = sc.nslice > 2                                                    # two planes per period: exact without further terms
    t = np.array([5e-3, -4e-3])
    k = mat + "_" + "".join(map(str, zone))
    print(k, "beams", len(g), "planes", sc.nslice, "kmax %.1f" % kmax, "tilt model error at 6.4 mrad: %.1e (without the linear term %.1e)" % (
        np.linalg.norm((R(t) - U0 - t[0] * Ux - t[1] * Uy)[:, 0]), np.linalg.norm((R(t) - U0)[:, 0])), "with quadratic terms %.1e" % np.linalg.norm((R(t) - U0 - t[0] * Ux - t[1] * Uy - t[0] ** 2 * Uxx - t[1] ** 2 * Uyy - t[0] * t[1] * Uxy)[:, 0]), flush=True)
    out.update({k + "_g": np.c_[g, np.zeros(len(g))], k + "_f": f, k + "_U": U0.astype(np.complex64), k + "_Ux": Ux.astype(np.complex64), k + "_Uy": Uy.astype(np.complex64)})
    if quad:
        out.update({k + "_Uxx": Uxx.astype(np.complex64), k + "_Uyy": Uyy.astype(np.complex64), k + "_Uxy": Uxy.astype(np.complex64)})
np.savez(sys.argv[1], **out)

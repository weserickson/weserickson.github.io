"""Self-contained replication of Fig. 2 of Borowka et al., arXiv:2302.08380.

Does everything in one pass:
  1. atomic constants for 85Rb from ARC (wavelengths, lifetimes, MW dipole);
  2. extraction of the paper's Fig. 2 data points and theory curves from the
     vector graphics of the PDF (page 3);
  3. five-level GKSL steady state per velocity class and beam position,
     5S1/2 -> 5P3/2 -> 55D5/2 -> 54F7/2 -> 5D5/2 (signal 5D5/2 -> 5P3/2);
  4. coherent Doppler average (1D Maxwell, 42 C) and projection on the Gaussian
     detection mode, signal = |<rho_s>|^2 with rho_s = <5P|rho|5D>;
  5. one overall scale fitted to the data, as in the paper, and the plot.

Paper parameters (Methods): Omega_p, Omega_c, Omega_d = 2pi x (8, 22, 17) MHz,
Delta_55D = 16 with Delta_54F = 0 (i.e. coupling detuned +16, MW -16), other
detunings 0, w0 = 100 um, T = 42 C. Transit rate = mean transverse speed / w0.

Usage:  python scripts/fig2_standalone.py path/to/2302.08380v2.pdf [--fast]
Writes results/fig2_standalone.png. ~1.7 min (--fast: ~25 s) on one core.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from arc import Rubidium85
from scipy.constants import c, e, epsilon_0, hbar, k as kB, physical_constants

PDF = next((a for a in sys.argv[1:] if not a.startswith("--")), "2302.08380v2.pdf")
FAST = "--fast" in sys.argv
TWO_PI = 2 * np.pi

# ----------------------------------------------------------------- parameters
OMEGA_P, OMEGA_C, OMEGA_D = 8.0, 22.0, 17.0           # 2pi*MHz, peak Rabi frequencies
DELTA_P, DELTA_C, DELTA_MW, DELTA_D = 0.0, 16.0, -16.0, 0.0   # 2pi*MHz, field detunings
T_CELL, T_BBR = 273.15 + 42.0, 273.15 + 26.5          # vapour; MW shield (blackbody)
W0 = 100e-6                                            # beam waist, m
TAU_5D = 238.5e-9                                      # measured 5D5/2 lifetime, s
DV, V_MAX = (1.0, 700.0) if FAST else (0.5, 700.0)    # velocity grid, m/s
N_S, S_MAX = (10, 4.0) if FAST else (16, 4.0)         # radial nodes in s = r^2/w0^2
I_MW = np.logspace(-10, -1, 31 if FAST else 61)        # MW intensities, W/m^2

# ------------------------------------------------------- 1. atomic constants
atom = Rubidium85()
G, P, D55, F54, D5 = (5, 0, 0.5), (5, 1, 1.5), (55, 2, 2.5), (54, 3, 3.5), (5, 2, 2.5)
lam = {n: c / abs(atom.getTransitionFrequency(*a, *b))
       for n, (a, b) in dict(p=(G, P), c=(P, D55), d=(D5, F54)).items()}
k_p, k_c, k_d = (TWO_PI / (lam[n] * 1e6) for n in "pcd")        # rad/um -> k*v in rad/us
# stretched sigma+ 55D5/2 mj=5/2 -> 54F7/2 mj=7/2 dipole
d_mw = abs(atom.getDipoleMatrixElement(*D55, 2.5, *F54, 3.5, 1)) * e * physical_constants["Bohr radius"][0]
gam = {  # decay rates in rad/us
    "5P": 1e-6 / atom.getStateLifetime(*P),
    "5D": 1e-6 / TAU_5D,
    "55D": 1e-6 / atom.getStateLifetime(*D55, temperature=T_BBR, includeLevelsUpTo=85),
    "54F": 1e-6 / atom.getStateLifetime(*F54, temperature=T_BBR, includeLevelsUpTo=84),
    "transit": np.sqrt(np.pi * kB * T_CELL / (2 * atom.mass)) / W0 * 1e-6,   # mean 2D speed / w0
}
omega_mw = abs(d_mw) * np.sqrt(2 * I_MW / (c * epsilon_0)) / hbar * 1e-6   # I = c eps0 E^2/2, rad/us
print(f"d_MW = {d_mw / (e * physical_constants['Bohr radius'][0]):.0f} a0 e; rates (2pi MHz): "
      + ", ".join(f"{n} {g / TWO_PI:.4g}" for n, g in gam.items()))

# ------------------------------------------- 2. paper data from the vector PDF
# Axis calibration from gridlines/ticks of page 3 (points): x 1e-10 at 104.81, 8 decades
# to 472.47; panel a y 10^1 at 236.95, 10^9 at 105.12; panel b y 0 at 311.1, 1 at 261.3.
drawings = pymupdf.open(PDF)[2].get_drawings()
x_of = lambda px: 10 ** (-10 + (px - 104.81) * 8 / (472.47 - 104.81))
y_of = {"a": lambda py: 10 ** (1 + (236.95 - py) * 8 / (236.95 - 105.12)),
        "b": lambda py: (311.1 - py) / (311.1 - 261.3)}
col = lambda d, key: tuple(round(v, 2) for v in d[key]) if d.get(key) else None
paper = {}
for panel, marker_rgb, line_rgb in (("a", (0.1, 0.32, 0.46), (0.0, 0.0, 0.5)),
                                    ("b", (0.75, 0.22, 0.17), (0.45, 0.13, 0.1))):
    yc = y_of[panel]
    # data markers: filled 8-segment paths of the marker colour (legend markers excluded)
    marks = [d["rect"] for d in drawings if d["type"] == "fs" and col(d, "color") == marker_rgb and len(d["items"]) == 8]
    marks = [((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2) for r in marks
             if not (r.x0 > 455 and (145 < r.y0 < 180 or 235 < r.y0 < 270))]
    # error bars: vertical single-segment strokes of the marker colour
    bars = [(it[1].x, min(it[1].y, it[2].y), max(it[1].y, it[2].y)) for d in drawings
            if d["type"] == "s" and col(d, "color") == marker_rgb and len(d["items"]) == 1
            for it in d["items"] if abs(it[1].x - it[2].x) < 0.01 and abs(it[1].y - it[2].y) > 0.01]
    rows = []
    for mx, my in marks:
        near = [b for b in bars if abs(b[0] - mx) < 0.3]
        b = min(near, key=lambda b: abs((b[1] + b[2]) / 2 - my)) if near else None
        rows.append((x_of(mx), yc(my), yc(b[2]) if b else np.nan, yc(b[1]) if b else np.nan))
    paper[panel + "_data"] = np.array(sorted(rows))
    # theory: the longest stroked polyline of the line colour
    line = max((d for d in drawings if d["type"] == "s" and col(d, "color") == line_rgb), key=lambda d: len(d["items"]))
    pts = np.array([(p.x, p.y) for p in [line["items"][0][1]] + [it[2] for it in line["items"]]])
    paper[panel + "_theory"] = np.c_[x_of(pts[:, 0]), yc(pts[:, 1])]
print("extracted:", {k: len(v) for k, v in paper.items()})

# --------------------------------------------- 3. Liouvillian building blocks
# Levels 0..4 = 5S, 5P, 55D, 54F, 5D. Row-major vec(rho): -i[H, .] -> -i(H x 1 - 1 x H^T).
N = 5
I5 = np.eye(N)
op = lambda i, j: np.outer(I5[i], I5[j])                                   # |i><j|
comm = lambda H: -1j * (np.kron(H, I5) - np.kron(I5, H.T))
diss = lambda L: np.kron(L, L.conj()) - 0.5 * (np.kron(L.conj().T @ L, I5) + np.kron(I5, (L.conj().T @ L).T))
P_det = np.stack([comm(-op(i, i)) for i in range(N)])                     # x cumulative detuning of level i
X_rabi = np.stack([comm(0.5 * (op(a, a + 1) + op(a + 1, a))) for a in range(4)])   # x Rabi of a <-> a+1
D = (diss(np.sqrt(gam["5P"]) * op(0, 1)) + diss(np.sqrt(gam["5D"]) * op(1, 4))       # 5P->5S, 5D->5P
     + diss(np.sqrt(gam["55D"]) * op(0, 2)) + diss(np.sqrt(gam["54F"]) * op(0, 3))   # Rydberg -> ground
     + sum(diss(np.sqrt(gam["transit"]) * op(0, k)) for k in range(N)))              # transit: rho -> |5S><5S|
trace_row = I5.reshape(-1).astype(complex)                                 # replaces one equation: Tr rho = 1
rhs = np.zeros(N * N, complex)
rhs[0] = 1
SIG = 1 * N + 4                                                            # flat index of <5P|rho|5D>

# ------------------------------------------- velocity classes and beam nodes
v = np.arange(-V_MAX, V_MAX + DV / 2, DV)
w_v = np.sqrt(atom.mass / (TWO_PI * kB * T_CELL)) * np.exp(-atom.mass * v**2 / (2 * kB * T_CELL)) * DV
x, wx = np.polynomial.legendre.leggauss(N_S)
s = 0.5 * S_MAX * (x + 1)                                                  # s = r^2/w0^2
w_s = 0.5 * S_MAX * wx * np.exp(-s)                                        # r dr x detection mode exp(-s)
# cumulative detunings (rad/us): probe along -z, coupling and decoupling along +z, MW Doppler neglected
d2 = TWO_PI * DELTA_P + k_p * v
d3 = d2 + TWO_PI * DELTA_C - k_c * v
d4 = d3 + TWO_PI * DELTA_MW
d5 = d4 - TWO_PI * DELTA_D + k_d * v
det = np.repeat(np.stack([0 * v, d2, d3, d4, d5], 1), N_S, axis=0)        # (Nv*Ns, 5)
L_static = D + np.einsum("bk,kij->bij", det, P_det)                       # detuning part, reused for every Omega_MW
prof = np.exp(-s)                                                          # optical field amplitude profile

# ------------------------------------- 4. steady state, average, signal power
rho_s = np.empty(I_MW.size, complex)
for n, om in enumerate(omega_mw):
    rabi = np.tile(np.stack([TWO_PI * OMEGA_P * prof, TWO_PI * OMEGA_C * prof,
                             np.full(N_S, om), TWO_PI * OMEGA_D * prof], 1), (v.size, 1))
    sig = np.empty(det.shape[0], complex)
    for c0 in range(0, det.shape[0], 20000):                               # chunks keep memory modest
        L = L_static[c0:c0 + 20000] + np.einsum("bk,kij->bij", rabi[c0:c0 + 20000], X_rabi)
        L[:, 0, :] = trace_row
        sig[c0:c0 + 20000] = np.linalg.solve(L, np.broadcast_to(rhs, (L.shape[0], N * N))[..., None])[:, SIG, 0]
    rho_s[n] = w_v @ sig.reshape(v.size, N_S) @ w_s
    print(f"\r  Omega_MW {n + 1}/{I_MW.size}", end="", flush=True)
print()
P_model = np.abs(rho_s) ** 2

# ------------------------------------------------- 5. scale fit and comparison
da, db, ta, tb = paper["a_data"], paper["b_data"], paper["a_theory"], paper["b_theory"]
on_I = lambda xq, yv: np.interp(np.log(xq), np.log(I_MW), yv)
sel = da[:, 0] > 1e-8                                                      # above the thermal noise floor
P_model *= np.exp(np.mean(np.log(da[sel, 1]) - on_I(da[sel, 0], np.log(P_model))))   # only free parameter
eff = (P_model / I_MW) / (P_model[0] / I_MW[0])
rms = lambda r: np.sqrt(np.mean((r - r.mean()) ** 2))
ok = ta[:, 0] >= I_MW[0]
print(f"rms ln P  vs paper theory {rms(np.log(ta[ok, 1]) - on_I(ta[ok, 0], np.log(P_model))):.3f},"
      f" vs data {rms(np.log(da[sel, 1]) - on_I(da[sel, 0], np.log(P_model))):.3f}")
print(f"rms eff   vs paper theory {np.sqrt(np.mean((on_I(tb[:, 0], eff) - tb[:, 1]) ** 2)):.3f},"
      f" vs data {np.sqrt(np.mean((on_I(db[:, 0], eff) - db[:, 1]) ** 2)):.3f}")
print(f"I(eff = 0.5): model {np.exp(np.interp(0.5, eff[::-1], np.log(I_MW[::-1]))):.2e},"
      f" paper theory {np.exp(np.interp(0.5, tb[::-1, 1], np.log(tb[::-1, 0]))):.2e} W/m^2")

plt.rcdefaults()                                                          # ARC changes the matplotlib style
fig, (axa, axb) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True, height_ratios=[2, 1.1])
for ax, d, t, colr in ((axa, da, ta, "#2b7bba"), (axb, db, tb, "#c0392b")):
    ax.errorbar(d[:, 0], d[:, 1], yerr=[d[:, 1] - d[:, 2], d[:, 3] - d[:, 1]], fmt="o", ms=4,
                elinewidth=1, color=colr, label="paper data", zorder=3)
    ax.plot(t[:, 0], t[:, 1], "k-", lw=2.5, alpha=0.35, label="paper theory")
    ax.grid(alpha=0.3)
axa.plot(I_MW, P_model, "-", color="#1a5276", lw=1.6, label="this model, paper parameters")
axb.plot(I_MW, eff, "-", color="#1a5276", lw=1.6)
axa.axhline(2.1e3, color="0.5", ls=":", lw=1)
axa.set(xscale="log", yscale="log", ylabel="Converted power (phot/s)", ylim=(10, 1e10))
axb.set(xscale="log", xlabel=r"MW intensity (W/m$^2$)", ylabel="Rel. efficiency", ylim=(-0.05, 1.3), xlim=(1e-10, 1e-1))
axa.text(0.01, 0.97, "a", transform=axa.transAxes, fontweight="bold", va="top")
axb.text(0.01, 0.97, "b", transform=axb.transAxes, fontweight="bold", va="top")
axa.legend(fontsize=8, loc="lower right")
fig.suptitle(r"Fig. 2, arXiv:2302.08380: $\Omega_{p,c,d}=2\pi\cdot(8,22,17)$ MHz, $\Delta_{55D}=16$, $\Delta_{54F}=0$", fontsize=10)
fig.tight_layout()
Path("results").mkdir(exist_ok=True)
fig.savefig("results/fig2_standalone.png", dpi=150)
print("wrote results/fig2_standalone.png")

"""Figures and numerical checks for Chapter 2 (Bayesian State Estimation).

Run from the repository root: python3 code/ch2.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

FONT = '/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-{}.otf'
for f in ['regular', 'italic', 'bold', 'bolditalic']:
    if os.path.exists(FONT.format(f)):
        fm.fontManager.addfont(FONT.format(f))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['TeX Gyre Pagella'],
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'TeX Gyre Pagella',
                     'mathtext.it': 'TeX Gyre Pagella:italic', 'mathtext.bf': 'TeX Gyre Pagella:bold',
                     'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.4,
                     'lines.linewidth': 1.3, 'legend.fontsize': 8})
FIG = os.path.join(os.path.dirname(__file__), '..', 'figs')
rng = np.random.default_rng(1)


def gauss(x, m, P):
    return np.exp(-0.5 * (x - m) ** 2 / P) / np.sqrt(2 * np.pi * P)


# ---- Example (KF for the random walk) + check against a grid Bayes filter
x0h, P0, Q, R, K = 0.0, 1.0, 0.05, 0.5, 60
x = x0h + np.sqrt(P0) * rng.standard_normal()
xs, ys = [], []
for k in range(K):
    x = x + np.sqrt(Q) * rng.standard_normal(); xs.append(x)
    ys.append(x + np.sqrt(R) * rng.standard_normal())
xs, ys = np.array(xs), np.array(ys)
m, P = x0h, P0
ms, Ps = [], []
for y in ys:
    mp, Pp = m, P + Q
    Kk = Pp / (Pp + R)
    m, P = mp + Kk * (y - mp), Pp * R / (Pp + R)
    ms.append(m); Ps.append(P)
ms, Ps = np.array(ms), np.array(Ps)
# grid evaluation of the Bayesian filtering equations
g = np.linspace(-12, 12, 4001); dg = g[1] - g[0]
dens = gauss(g, x0h, P0)
T = gauss(g[:, None], g[None, :], Q)            # T[i,j] = p(x_k = g_i | x_{k-1} = g_j)
err = 0.0
for k, y in enumerate(ys):
    dens = T @ dens * dg                        # prediction (Chapman-Kolmogorov)
    dens = gauss(y, g, R) * dens                # update (Bayes)
    dens /= dens.sum() * dg
    mg = (g * dens).sum() * dg; Pg = ((g - mg) ** 2 * dens).sum() * dg
    err = max(err, abs(mg - ms[k]), abs(Pg - Ps[k]))
print('KF vs grid Bayes filter: max |difference| in mean/variance = %.2e' % err)
assert err < 1e-6
kk = np.arange(1, K + 1)
fig, ax = plt.subplots(figsize=(6.3, 2.4))
ax.fill_between(kk, ms - 3 * np.sqrt(Ps), ms + 3 * np.sqrt(Ps), color='tab:blue', alpha=0.2, lw=0)
ax.plot(kk, xs, 'k', label=r'state $x_k$')
ax.plot(kk, ys, '.', color='0.5', ms=3, label=r'output $y_k$')
ax.plot(kk, ms, color='tab:blue', label=r'estimate $\hat x_k$')
ax.set_xlabel(r'step $k$'); ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_rw_kf.pdf'))

# ---- Linearized Gaussian approximation of g(theta) = (cos, sin)
m = 0.8
G = np.array([-np.sin(m), np.cos(m)])
# Jacobian check by central differences
h = 1e-6
Gfd = (np.array([np.cos(m + h), np.sin(m + h)]) - np.array([np.cos(m - h), np.sin(m - h)])) / (2 * h)
assert np.max(np.abs(Gfd - G)) < 1e-8
fig, ax = plt.subplots(1, 2, figsize=(6.3, 3.0))
for a, P in zip(ax, [0.01, 0.5]):
    th = m + np.sqrt(P) * rng.standard_normal(1500)
    a.plot(np.cos(th), np.sin(th), '.', color='0.45', ms=2)
    t = np.linspace(-3 * np.sqrt(P), 3 * np.sqrt(P), 2)
    a.plot(np.cos(m) + G[0] * t, np.sin(m) + G[1] * t, color='tab:blue', lw=2.2)
    tt = np.linspace(0, 2 * np.pi, 400); a.plot(np.cos(tt), np.sin(tt), 'k', lw=0.5)
    a.plot(np.cos(m), np.sin(m), 'o', color='tab:blue', ms=4)
    a.set_aspect('equal'); a.set_xlim(-2.2, 2.2); a.set_ylim(-1.6, 2.2)
    a.set_title(r'$P=%g$' % P)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_lin.pdf'))

# ---- Example (EKF for the rotating angle)
om, dt, Q, sig, th0h, P0, K = 0.5, 0.1, 1e-3, 0.3, 0.0, 1.0, 150
th = th0h + np.sqrt(P0) * rng.standard_normal()
m, P = th0h, P0
TH, M, PP = [], [], []
for k in range(K):
    th = th + om * dt + np.sqrt(Q) * rng.standard_normal()
    y = np.array([np.cos(th), np.sin(th)]) + sig * rng.standard_normal(2)
    mp, Pp = m + om * dt, P + Q
    H = np.array([[-np.sin(mp)], [np.cos(mp)]])
    S = Pp * H @ H.T + sig ** 2 * np.eye(2)
    Kg = Pp * H.T @ np.linalg.inv(S)
    # closed form in the text: K = Pp/(Pp+sig^2) H^T
    assert np.allclose(Kg, Pp / (Pp + sig ** 2) * H.T)
    z = y - np.array([np.cos(mp), np.sin(mp)])
    m = mp + (Kg @ z).item(); P = Pp - (Kg @ S @ Kg.T).item()
    TH.append(th); M.append(m); PP.append(P)
TH, M, PP = map(np.array, (TH, M, PP))
kk = np.arange(1, K + 1)
nees = np.mean((TH - M) ** 2 / PP)
print('angle EKF: mean normalized squared error %.3f (1 for a consistent filter)' % nees)
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.4))
ax[0].fill_between(kk, M - 3 * np.sqrt(PP), M + 3 * np.sqrt(PP), color='tab:blue', alpha=0.2, lw=0)
ax[0].plot(kk, TH, 'k', label=r'$\theta_k$'); ax[0].plot(kk, M, color='tab:blue', label=r'$\hat\theta_k$')
ax[0].set_xlabel(r'step $k$'); ax[0].set_ylabel('rad'); ax[0].legend(loc='upper left')
ax[1].plot(kk, TH - M, 'k', label=r'$\theta_k-\hat\theta_k$')
ax[1].plot(kk, 3 * np.sqrt(PP), color='tab:blue', ls='--'); ax[1].plot(kk, -3 * np.sqrt(PP), color='tab:blue', ls='--')
ax[1].set_xlabel(r'step $k$'); ax[1].set_ylim(-1.5, 1.5); ax[1].legend(loc='upper right')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_angle_ekf.pdf'))
print('all Chapter 2 checks passed')

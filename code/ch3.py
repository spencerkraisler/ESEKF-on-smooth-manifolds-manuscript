"""Figures and numerical checks for Chapter 3 (The Error-State Extended Kalman Filter).

Run from the repository root: python3 code/ch3.py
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
rng = np.random.default_rng(3)


def gauss(x, m, P):
    return np.exp(-0.5 * (x - m) ** 2 / P) / np.sqrt(2 * np.pi * P)


def jac(g, n, *args):
    """Jacobian of g(v) at v = 0 in R^n by complex-step differentiation (exact to rounding)."""
    eps = 1e-30
    cols = []
    for i in range(n):
        v = np.zeros(n, dtype=complex); v[i] = 1j * eps
        cols.append(np.atleast_1d(g(v, *args)).imag / eps)
    return np.array(cols).T


# ---------------------------------------------------------------- E1: ESKF = KF
x0h, P0, Q, R, K = 0.0, 1.0, 0.05, 0.5, 60
x = x0h + np.sqrt(P0) * rng.standard_normal()
xs, ys = [], []
for k in range(K):
    x = x + np.sqrt(Q) * rng.standard_normal(); xs.append(x)
    ys.append(x + np.sqrt(R) * rng.standard_normal())
# Kalman filter
m, P = x0h, P0
kf = []
for y in ys:
    mp, Pp = m, P + Q
    Kk = Pp / (Pp + R)
    m, P = mp + Kk * (y - mp), Pp - Kk * (Pp + R) * Kk
    kf.append((mp, Pp, m, P))
# error-state Kalman filter: error dynamics e^- = e + q, innovation z = e^- + r
xh, P = x0h, P0
esk = []
for y in ys:
    xp, Pp = xh, P + Q                         # prediction (error mean stays 0)
    z = y - xp                                  # innovation
    S = Pp + R; Kk = Pp / S
    eh, Pbar = Kk * z, Pp - Kk * S * Kk         # error update
    xh = xp + eh                                # injection
    P = Pbar                                    # reset (error mean back to 0)
    esk.append((xp, Pp, xh, P))
d = np.max(np.abs(np.array(kf) - np.array(esk)))
print('E1: ESKF vs KF, max |difference| = %.1e' % d)
assert d < 1e-14
# error densities are the state densities translated: check by Monte Carlo at step 1
N = 400000
x0 = x0h + np.sqrt(P0) * rng.standard_normal(N)
x1 = x0 + np.sqrt(Q) * rng.standard_normal(N)
y1 = x1 + np.sqrt(R) * rng.standard_normal(N)
xp1, Pp1 = x0h, P0 + Q
K1 = Pp1 / (Pp1 + R)
e1m = x1 - xp1                                   # predicted error
eh1 = K1 * (y1 - xp1)                            # estimated error
e1 = x1 - (xp1 + eh1)                            # filtered error
print('E1 Monte Carlo: Var e1- = %.4f (P1- = %.4f), Var e1 = %.4f (P1 = %.4f), '
      'E[e1 eh1] = %.1e' % (e1m.var(), Pp1, e1.var(), Pp1 * R / (Pp1 + R), np.mean(e1 * eh1)))
assert abs(e1m.var() - Pp1) < 0.01 and abs(e1.var() - Pp1 * R / (Pp1 + R)) < 0.01
assert np.allclose(e1m, eh1 + e1)

# figure: densities of the state and of the error at step k = 1
k1 = 0
xp, Pp, xh1, P1 = esk[k1]
y = ys[k1]; xt = xs[k1]
eh = xh1 - xp
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
g = np.linspace(-3.2, 3.2, 600)
ax[0].plot(g, gauss(g, xp, Pp), color='tab:gray', ls='--', label=r'$p(x_1)$')
ax[0].plot(g, gauss(g, xh1, P1), color='tab:blue', label=r'$p(x_1\,|\,y_1)$')
ax[0].axvline(xt, color='k', lw=1); ax[0].text(xt, 0.72, r' $x_1$', va='top')
ax[0].plot([y], [0], 'v', color='tab:red', ms=6, clip_on=False, zorder=5, label=r'$y_1$')
ax[0].set_xlabel(r'state $x$'); ax[0].legend(loc='upper left')
ax[1].plot(g, gauss(g, 0, Pp), color='tab:gray', ls='--', label=r'$p(\delta x_1^-)$')
ax[1].plot(g, gauss(g, eh, P1), color='tab:orange', label=r'$p(\delta x_1^-\,|\,y_1)$')
ax[1].plot(g, gauss(g, 0, P1), color='tab:blue', label=r'$p(\delta x_1\,|\,y_1)$')
ax[1].axvline(xt - xp, color='k', lw=1); ax[1].text(xt - xp, 0.72, r' $\delta x_1^-$', va='top')
ax[1].annotate('', xy=(eh, 0.05), xytext=(0, 0.05),
               arrowprops=dict(arrowstyle='->', color='tab:orange', lw=1.3))
ax[1].text(eh / 2, 0.075, r'$\delta\hat x_1$', ha='center', color='tab:orange')
ax[1].set_xlabel(r'error'); ax[1].legend(loc='upper left')
ax[0].set_ylim(0, 0.75)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_rw_error.pdf'))
print('E1 figure: x1^- = %.3f, P1^- = %.3f, y1 = %.3f, x1 = %.3f, ehat1 = %.3f, P1 = %.3f'
      % (xp, Pp, y, xt, eh, P1))

# ---------------------------------------------------------------- E2: ESEKF = EKF
om, dt, Q, sig, th0h, P0, K = 0.5, 0.1, 1e-3, 0.3, 0.0, 1.0, 150
f = lambda x, q: x + om * dt + q
h = lambda x, r: np.array([np.cos(x), np.sin(x)]) + r
th = th0h + np.sqrt(P0) * rng.standard_normal()
TH, YS = [], []
for k in range(K):
    th = th + om * dt + np.sqrt(Q) * rng.standard_normal()
    TH.append(th); YS.append(h(th, sig * rng.standard_normal(2)))
TH = np.array(TH)
# EKF in state form (Definition 2.11), analytic Jacobians
m, P = th0h, P0
ekf = []
for y in YS:
    mp, Pp = m + om * dt, P + Q
    H = np.array([[-np.sin(mp)], [np.cos(mp)]])
    S = Pp * H @ H.T + sig ** 2 * np.eye(2)
    Kg = Pp * H.T @ np.linalg.inv(S)
    m = mp + (Kg @ (y - h(mp, 0))).item(); P = Pp - (Kg @ S @ Kg.T).item()
    ekf.append((mp, Pp, m, P))
# ESEKF in error form: error dynamics phi and error output map psi, Jacobians at 0 by complex step
xh, P = th0h, P0
es, EH = [], []
for y in YS:
    phi = lambda v, xh=xh: f(xh + v[0], v[1]) - f(xh, 0)          # v = (e, q)
    J = jac(phi, 2); A, L = J[0, 0], J[0, 1]
    assert abs(phi(np.zeros(2))) == 0
    xp = f(xh, 0)
    Pp = A * P * A + L * Q * L
    psi = lambda v, xp=xp: h(xp + v[0], v[1:]) - h(xp, np.zeros(2))   # v = (e^-, r)
    J = jac(psi, 3); H, M = J[:, :1], J[:, 1:]
    assert np.all(psi(np.zeros(3)) == 0)
    z = y - h(xp, np.zeros(2))
    S = Pp * H @ H.T + M @ (sig ** 2 * np.eye(2)) @ M.T
    Kg = Pp * H.T @ np.linalg.inv(S)
    eh = (Kg @ z).item(); Pbar = Pp - (Kg @ S @ Kg.T).item()
    xh = xp + eh; P = Pbar
    es.append((xp, Pp, xh, P)); EH.append(eh)
d = np.max(np.abs(np.array(ekf) - np.array(es)))
print('E2: ESEKF (error form, complex-step Jacobians) vs EKF, max |difference| = %.1e' % d)
assert d < 1e-12
es = np.array(es); EH = np.array(EH)
EM = TH - es[:, 0]                       # predicted error e_k^-
Kp = 40
kk = np.arange(1, Kp + 1); es = es[:Kp]; EM = EM[:Kp]; EH = EH[:Kp]
fig, ax = plt.subplots(figsize=(6.3, 2.4))
ax.fill_between(kk, -3 * np.sqrt(es[:, 1]), 3 * np.sqrt(es[:, 1]), color='tab:gray', alpha=0.2, lw=0,
                label=r'$\pm3(P_k^-)^{1/2}$')
ax.plot(kk, EM, 'k', marker='.', ms=4, label=r'$\delta x_k^-=\theta_k-\hat\theta_k^-$')
ax.plot(kk, EH, color='tab:orange', marker='.', ms=4, label=r'$\delta\hat x_k=K_kz_k$')
ax.set_xlabel(r'step $k$'); ax.set_ylabel('rad'); ax.set_ylim(-1.5, 1.5)
ax.legend(loc='upper right', ncol=3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_angle_esekf.pdf'))
print('all Chapter 3 checks passed')

# ---------------------------------------------------------------- E2: error output map figure
thp = 0.8                                     # predicted angle
v = np.linspace(-np.pi, np.pi, 400)
circ = np.array([np.cos(thp + v) - np.cos(thp), np.sin(thp + v) - np.sin(thp)])
Hk = np.array([-np.sin(thp), np.cos(thp)])
vtrue, rr = 1.0, np.array([0.10, -0.30])
z = np.array([np.cos(thp + vtrue) - np.cos(thp), np.sin(thp + vtrue) - np.sin(thp)]) + rr
proj = (Hk @ z) * Hk
fig, ax = plt.subplots(figsize=(3.6, 3.3))
ax.plot(circ[0], circ[1], 'k', lw=1, label=r'$\psi_k(v,0)$')
t = np.linspace(-1.6, 1.6, 2)
ax.plot(t * Hk[0], t * Hk[1], color='tab:blue', label=r'$H_kv$')
ax.plot([0], [0], 'ko', ms=4)
ax.annotate('', xy=z, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='tab:red', lw=1.3))
ax.text(z[0] - 0.05, z[1] - 0.17, r'$z_k$', color='tab:red', ha='center')
ax.plot([z[0], proj[0]], [z[1], proj[1]], color='tab:gray', ls=':', lw=1)
ax.plot(*proj, 'o', color='tab:blue', ms=4)
ax.text(proj[0] + 0.08, proj[1] + 0.08, r'$(H_k^{\mathsf{T}}z_k)H_k$', color='tab:blue', ha='left')
ax.set_aspect('equal'); ax.set_xlim(-2.0, 1.1); ax.set_ylim(-2.0, 1.1)
ax.legend(loc='lower right')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_error_output.pdf'))
print('error output map figure written')

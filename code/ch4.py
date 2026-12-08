"""Figures and numerical checks for Chapter 4 (Smooth Manifolds and Random Points).

Run from the repository root: python3 code/ch4.py
"""
import os
import numpy as np
from scipy.linalg import expm
from scipy.integrate import quad, dblquad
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
rng = np.random.default_rng(4)


def check(name, err, tol=1e-9):
    print(f'{name:58s} {err:.2e}  {"ok" if err < tol else "FAIL"}')
    assert err < tol, name


def num_jac(g, x0, h=1e-6):
    """Central-difference Jacobian of a vector-valued g at x0 (columns = partials)."""
    cols = []
    for i in range(len(x0)):
        e = np.zeros(len(x0)); e[i] = h
        cols.append((np.ravel(g(x0 + e)) - np.ravel(g(x0 - e))) / (2 * h))
    return np.array(cols).T


# ---------------------------------------------------------------- sphere S^2
def lonlat(lam, beta):
    return np.array([np.cos(lam) * np.cos(beta), np.sin(lam) * np.cos(beta), np.sin(beta)])


def basis_S2(x):
    """Longitude-latitude tangent basis E_x (3x2), defined off the poles."""
    lam, beta = np.arctan2(x[1], x[0]), np.arcsin(x[2])
    e_lam = np.array([-np.sin(lam), np.cos(lam), 0.0])
    e_beta = np.array([-np.cos(lam) * np.sin(beta), -np.sin(lam) * np.sin(beta), np.cos(beta)])
    return np.column_stack([e_lam, e_beta])


def boxplus_S2(x, th):
    v = basis_S2(x) @ th
    return (x + v) / np.linalg.norm(x + v)


def boxminus_S2(y, x):
    return basis_S2(x).T @ y / (x @ y)


x = lonlat(0.7, 0.5)
E = basis_S2(x)
check('S2: E_x^T E_x = I', np.abs(E.T @ E - np.eye(2)).max())
check('S2: x^T E_x = 0', np.abs(x @ E).max())
for _ in range(5):
    th = rng.normal(size=2) * 2
    check('S2: (x [+] th) [-] x = th', np.abs(boxminus_S2(boxplus_S2(x, th), x) - th).max())
# retraction curve has velocity E_x th at 0
th = np.array([0.3, -0.8])
vel = num_jac(lambda t: boxplus_S2(x, t[0] * th), np.zeros(1))[:, 0]
check('S2: d/dt (x [+] t th)|0 = E_x th', np.abs(vel - E @ th).max(), 1e-8)
# area factor of lon-lat parametrization is cos(beta)
lam0, beta0 = 0.4, -0.9
G = num_jac(lambda p: lonlat(p[0], p[1]), np.array([lam0, beta0]))
check('S2: sqrt det(G^T G) = cos(beta) (lon-lat)', abs(np.sqrt(np.linalg.det(G.T @ G)) - np.cos(beta0)), 1e-8)
area = dblquad(lambda b, l: np.cos(b), 0, 2 * np.pi, -np.pi / 2, np.pi / 2)[0]
check('S2: total area = 4 pi', abs(area - 4 * np.pi), 1e-8)
# area factor of theta -> x [+] theta is (1+|theta|^2)^(-3/2)
for _ in range(3):
    th = rng.normal(size=2)
    G = num_jac(lambda t: boxplus_S2(x, t), th)
    check('S2: J(theta) = (1+|theta|^2)^(-3/2)',
          abs(np.sqrt(np.linalg.det(G.T @ G)) - (1 + th @ th) ** -1.5), 1e-8)


# ---------------------------------------------------------------- SO(3)
def skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def boxplus_SO3(X, th):
    return X @ expm(-skew(th))


def boxminus_SO3(Y, X):
    """Unique theta with |theta| < pi and expm(-[theta x]) = X^T Y."""
    R = X.T @ Y
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    W = (R - R.T) / 2                          # = -sin(a)/a [theta x]
    w = np.array([W[2, 1], W[0, 2], W[1, 0]])
    return -w if a < 1e-12 else -a / np.sin(a) * w


X = expm(skew(rng.normal(size=3)))
check('SO3: X^T X = I', np.abs(X.T @ X - np.eye(3)).max(), 1e-12)
th = rng.normal(size=3)
V = -X @ skew(th)
check('SO3: X^T V skew (tangent)', np.abs(X.T @ V + (X.T @ V).T).max(), 1e-12)
for _ in range(5):
    th = rng.normal(size=3); th *= rng.uniform(0, 3.0) / np.linalg.norm(th)
    check('SO3: (X [+] th) [-] X = th', np.abs(boxminus_SO3(boxplus_SO3(X, th), X) - th).max())
# X [+] t th rotates about axis th: th is fixed
check('SO3: expm(-[th x]) th = th', np.abs(expm(-skew(th)) @ th - th).max(), 1e-12)
# matrix of dh_X for h(X) = X b is X [b x]
b = np.array([0.0, 0.0, 1.0]) + 0.3 * rng.normal(size=3)
Hm = num_jac(lambda t: boxplus_SO3(X, t) @ b - X @ b, np.zeros(3))
check('SO3: [dh_X] = X [b x] for h(X) = X b', np.abs(Hm - X @ skew(b)).max(), 1e-8)
# area factor with the Frobenius inner product on R^{3x3}
for r in [0.3, 1.2, 2.5]:
    th = rng.normal(size=3); th *= r / np.linalg.norm(th)
    G = num_jac(lambda t: boxplus_SO3(X, t), th)
    J = np.sqrt(np.linalg.det(G.T @ G))
    check('SO3: J(theta) = 2^(3/2) 2(1-cos r)/r^2', abs(J - 2 ** 1.5 * 2 * (1 - np.cos(r)) / r ** 2), 1e-7)
vol = quad(lambda r: 4 * np.pi * r ** 2 * 2 ** 1.5 * 2 * (1 - np.cos(r)) / r ** 2, 0, np.pi)[0]
check('SO3: volume = 16 sqrt(2) pi^2', abs(vol - 16 * np.sqrt(2) * np.pi ** 2), 1e-8)


# ---------------------------------------------------------------- concentrated Gaussian on S^2
xh = lonlat(0.6, 0.55)
P = np.diag([0.30 ** 2, 0.12 ** 2])
Pi = np.linalg.inv(P)


def dens_S2(y):
    """Density w.r.t. surface measure of xh [+] delta, delta ~ N(0, P); zero off the hemisphere."""
    if xh @ y <= 0:
        return 0.0
    t = boxminus_S2(y, xh)
    g = np.exp(-0.5 * t @ Pi @ t) / (2 * np.pi * np.sqrt(np.linalg.det(P)))
    return g / (1 + t @ t) ** -1.5


tot = dblquad(lambda b_, l_: dens_S2(lonlat(l_, b_)) * np.cos(b_), 0, 2 * np.pi, -np.pi / 2, np.pi / 2,
              epsabs=1e-10)[0]
check('S2: concentrated Gaussian density integrates to 1', abs(tot - 1), 1e-6)
# Monte Carlo: probability of a lon-lat box
D = rng.multivariate_normal(np.zeros(2), P, size=400000)
Y = np.array([boxplus_S2(xh, d) for d in D[:40000]])
lam_s, beta_s = np.arctan2(Y[:, 1], Y[:, 0]), np.arcsin(Y[:, 2])
box = (0.5, 0.9, 0.5, 0.7)
mc = np.mean((lam_s > box[0]) & (lam_s < box[1]) & (beta_s > box[2]) & (beta_s < box[3]))
ex = dblquad(lambda b_, l_: dens_S2(lonlat(l_, b_)) * np.cos(b_), box[0], box[1], box[2], box[3])[0]
print(f'{"S2: P(box) Monte Carlo vs density integral":58s} {mc:.4f} vs {ex:.4f}')
assert abs(mc - ex) < 0.01


# concentrated Gaussian on SO(3): x [-] xh is an odd function of delta, so x is centered at xh
for sd in [0.3, 1.5]:
    Ps = np.diag([sd, 0.7 * sd, 0.5 * sd]) ** 2
    Dm = rng.multivariate_normal(np.zeros(3), Ps, size=20000)
    W = np.array([boxminus_SO3(boxplus_SO3(X, d), X) for d in Dm])
    odd = max(np.abs(boxminus_SO3(boxplus_SO3(X, -d), X) + boxminus_SO3(boxplus_SO3(X, d), X)).max() for d in Dm[:200])
    check('SO3: x [-] xh odd in delta', odd, 1e-9)
    tail = np.mean(np.linalg.norm(Dm, axis=1) >= np.pi)
    print(f'{"SO3: sd=%.1f  P(|delta|>=pi)=%.3f  mean(x[-]xh)" % (sd, tail):58s} {np.abs(W.mean(0)).max():.3f}'
          f'   |Cov - P|/|P| = {np.linalg.norm(np.cov(W.T) - Ps) / np.linalg.norm(Ps):.3f}')

# ---------------------------------------------------------------- figures
def sphere_axes(ax, elev=22, azim=28):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 49), np.linspace(-np.pi / 2, np.pi / 2, 25))
    ax.plot_wireframe(np.cos(u) * np.cos(v), np.sin(u) * np.cos(v), np.sin(v),
                      color='0.75', linewidth=0.35)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_xlim(-0.9, 0.9); ax.set_ylim(-0.9, 0.9); ax.set_zlim(-0.9, 0.9)


# Figure: tangent plane, curve and velocity
x = lonlat(0.15, 0.5); E = basis_S2(x)
fig = plt.figure(figsize=(3.6, 3.4))
ax = fig.add_subplot(projection='3d'); sphere_axes(ax, elev=15, azim=60)
s = np.linspace(-0.5, 0.5, 2)
A, Bm = np.meshgrid(s, s)
Tp = x[:, None, None] + E[:, 0, None, None] * A + E[:, 1, None, None] * Bm
ax.plot_surface(Tp[0], Tp[1], Tp[2], color='C0', alpha=0.25, linewidth=0)
w = np.array([0.8, 0.6]); vvec = E @ w
t = np.linspace(-1.0, 1.0, 100)
c = np.array([np.cos(tt) * x + np.sin(tt) * vvec / np.linalg.norm(vvec) for tt in t * 0.7]).T
ax.plot(*c, color='C1', lw=1.6)
ax.quiver(*x, *(0.45 * vvec), color='k', arrow_length_ratio=0.18, lw=1.3)
ax.scatter(*x, color='k', s=12, depthshade=False)
ax.text(*(x - 0.12 * E[:, 1] - 0.05 * E[:, 0]), r'$x$')
ax.text(*(x + 0.5 * vvec + 0.04 * E[:, 1]), r'$v$')
ax.text(*c[:, 5], r'$c$', color='C1')
ax.text(*(x + 0.55 * E[:, 0] - 0.55 * E[:, 1]), r'$T_xM$', color='C0')
fig.subplots_adjust(0, 0, 1, 1)
fig.savefig(os.path.join(FIG, 'fig_tangent.pdf'))

# Figure: retraction on the great circle through x along v
fig, ax = plt.subplots(figsize=(3.6, 3.0))
t = np.linspace(-0.3, 2.2, 200)
ax.plot(np.cos(t), np.sin(t), color='0.5')
xx = np.array([1.0, 0.0]); v = np.array([0.0, 0.9])
ax.plot([1, 1], [-0.35, 1.25], color='C0', lw=1.0)
R = (xx + v) / np.linalg.norm(xx + v)
ax.annotate('', xy=xx + v, xytext=xx, arrowprops=dict(arrowstyle='-|>', color='k', lw=1.3))
ax.plot([0, (xx + v)[0]], [0, (xx + v)[1]], color='0.4', ls='--', lw=0.9)
for p in [xx, R]:
    ax.plot(*p, 'ko', ms=3.5)
ax.plot(*(xx + v), 'o', ms=3.5, mfc='white', mec='k')
ax.plot(0, 0, 'k+', ms=6)
ax.text(1.04, -0.08, r'$x$')
ax.text(1.04, 0.45, r'$v=E_x\theta$')
ax.text(1.04, 0.92, r'$x+v$')
ax.text(R[0] - 0.42, R[1] + 0.06, r'$x\boxplus\theta$')
ax.text(1.04, -0.3, r'$T_xM$', color='C0')
ax.text(-0.75, 0.45, r'$M$', color='0.4')
ax.set_aspect('equal'); ax.set_xlim(-0.9, 1.75); ax.set_ylim(-0.4, 1.3)
ax.set_axis_off()
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_retraction.pdf'))

# Figure: concentrated Gaussian on S^2
n = 1500
D = rng.multivariate_normal(np.zeros(2), P, size=n)
Y = np.array([boxplus_S2(xh, d) for d in D])
fig = plt.figure(figsize=(6.3, 2.9))
a1 = fig.add_subplot(1, 2, 1)
a1.scatter(D[:, 0], D[:, 1], s=1.5, color='C0', alpha=0.5)
a1.plot(0, 0, 'k+', ms=7)
a1.set_xlim(-1.1, 1.1); a1.set_ylim(-1.1, 1.1); a1.set_aspect('equal')
a1.set_xlabel(r'$\theta_1$ (longitude direction)'); a1.set_ylabel(r'$\theta_2$ (latitude direction)')
a1.set_title(r'$\delta\sim\mathrm{N}(0,P)$ in $\mathbb{R}^2$')
a2 = fig.add_subplot(1, 2, 2, projection='3d'); sphere_axes(a2, elev=25, azim=20)
a2.scatter(Y[:, 0], Y[:, 1], Y[:, 2], s=1.5, color='C0', alpha=0.5, depthshade=False)
a2.scatter(*xh, color='k', s=14, marker='+', depthshade=False)
a2.text(*(xh * 1.08 + np.array([0, 0, 0.08])), r'$\hat x$')
a2.set_title(r'$x=\hat x\boxplus\delta$ on $S^2$')
fig.subplots_adjust(left=0.08, right=1.0, bottom=0.14, top=0.9, wspace=0.05)
fig.savefig(os.path.join(FIG, 'fig_conc_gauss.pdf'))
print('figures written')

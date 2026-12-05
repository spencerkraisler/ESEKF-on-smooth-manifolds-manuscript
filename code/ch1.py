"""Figures and numerical checks for Chapter 1 (Probability).

Run from the repository root: python3 code/ch1.py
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


def gauss(x, m, P):
    return np.exp(-0.5 * (x - m) ** 2 / P) / np.sqrt(2 * np.pi * P)


# ---- Example 1.x (noisy angle): prior, likelihood, posterior
m, P, sig = 0.5, 1.0, 0.3
y = np.array([-0.35, 0.95])
th = np.linspace(-4.0, 7.0, 20001)
prior = gauss(th, m, P)
lik = np.exp(-0.5 * ((y[0] - np.cos(th)) ** 2 + (y[1] - np.sin(th)) ** 2) / sig ** 2) / (2 * np.pi * sig ** 2)
post = prior * lik
post /= np.trapezoid(post, th)
pm = np.trapezoid(th * post, th)
print('angle: posterior mean %.4f, posterior sd %.4f' % (pm, np.sqrt(np.trapezoid((th - pm) ** 2 * post, th))))
fig, ax = plt.subplots(figsize=(6.3, 2.3))
ax.plot(th, prior, 'k--', label=r'prior $p(\theta)$')
ax.plot(th, lik / lik.max() * post.max() * 0.6, color='tab:blue', label=r'likelihood $p(y\,|\,\theta)$ (scaled)')
ax.plot(th, post, 'k', label=r'posterior $p(\theta\,|\,y)$')
ax.set_xlabel(r'$\theta$ (rad)')
ax.legend(loc='upper right')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_angle_bayes.pdf'))

# ---- Example 1.x (one output of the random walk): conditioning a joint Gaussian
m, P, R, y0 = 0.0, 1.0, 0.5, 1.2
S = np.array([[P, P], [P, P + R]])
mu_c, var_c = m + P / (P + R) * (y0 - m), P * R / (P + R)
print('conditioning: mean %.4f (text 0.8), var %.4f (text 1/3)' % (mu_c, var_c))
assert abs(mu_c - 0.8) < 1e-12 and abs(var_c - 1 / 3) < 1e-12
xs = np.linspace(-3, 3, 400); ys = np.linspace(-3, 3, 400)
Xg, Yg = np.meshgrid(xs, ys)
Si = np.linalg.inv(S)
Z = np.exp(-0.5 * (Si[0, 0] * Xg ** 2 + 2 * Si[0, 1] * Xg * Yg + Si[1, 1] * Yg ** 2))
# check: the normalized slice equals the conditional density
sl = np.exp(-0.5 * (Si[0, 0] * xs ** 2 + 2 * Si[0, 1] * xs * y0 + Si[1, 1] * y0 ** 2))
sl /= np.trapezoid(sl, xs)
d = np.max(np.abs(sl - gauss(xs, mu_c, var_c))); print("slice vs conditional density, max diff %.2e" % d); assert d < 1e-4
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.6))
ax[0].contour(Xg, Yg, Z, levels=[0.05, 0.2, 0.4, 0.6, 0.8], colors='k', linewidths=0.8)
ax[0].axhline(y0, color='tab:blue'); ax[0].set_aspect('equal')
ax[0].set_xlabel(r'$x$'); ax[0].set_ylabel(r'$y$'); ax[0].set_title(r'$p(x,y)$')
ax[1].plot(xs, gauss(xs, m, P), 'k--', label=r'$p(x)$')
ax[1].plot(xs, sl, color='tab:blue', label=r'$p(x\,|\,y=1.2)$')
ax[1].set_xlabel(r'$x$'); ax[1].legend(loc='upper left')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_gauss_cond.pdf'))

# ---- Example 1.x (scalar random walk): x_k ~ N(m0, P0 + k Q), Monte Carlo check
rng = np.random.default_rng(0)
m0, P0, Q, k, n = 1.0, 0.5, 0.2, 10, 400000
x = m0 + np.sqrt(P0) * rng.standard_normal(n)
for _ in range(k):
    x = x + np.sqrt(Q) * rng.standard_normal(n)
print('random walk: sample mean %.4f (m0=%.1f), sample var %.4f (P0+kQ=%.1f)' % (x.mean(), m0, x.var(), P0 + k * Q))
assert abs(x.mean() - m0) < 0.01 and abs(x.var() - (P0 + k * Q)) < 0.02

# ---- Theorem (MMSE) and Lemma (conditional Gaussian) on a random 3+2 joint Gaussian
A = rng.standard_normal((5, 5)); Sig = A @ A.T + 0.5 * np.eye(5); mu = rng.standard_normal(5)
Ax, C, B = Sig[:3, :3], Sig[:3, 3:], Sig[3:, 3:]
z = rng.multivariate_normal(mu, Sig, size=400000)
xs_, ys_ = z[:, :3], z[:, 3:]
xhat = mu[:3] + (ys_ - mu[3:]) @ np.linalg.solve(B, C.T)
e = xs_ - xhat
print('MMSE: E[e] =', np.round(e.mean(0), 3), ' Cov e vs A - C B^-1 C^T max diff %.3f'
      % np.max(np.abs(np.cov(e.T) - (Ax - C @ np.linalg.solve(B, C.T)))))
g = xhat + 0.3 * np.sin(ys_[:, :1])   # another estimator
lhs = np.mean(np.sum((xs_ - g) ** 2, 1)); rhs = np.mean(np.sum(e ** 2, 1)) + np.mean(np.sum((xhat - g) ** 2, 1))
print('MMSE decomposition: %.4f vs %.4f' % (lhs, rhs))
assert abs(lhs - rhs) < 0.02 * lhs
print('all Chapter 1 checks passed')

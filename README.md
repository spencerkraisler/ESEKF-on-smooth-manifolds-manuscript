# Error-State Extended Kalman Filter on Smooth Manifolds: A Bayesian Introduction

Spencer Kraisler. Draft.

**[Read the latest PDF](esekf.pdf)** (also attached to the [latest release](../../releases/latest)).

A textbook-style introduction to the discrete-time error-state extended Kalman filter on smooth manifolds, in the Bayesian state-estimation framework.

1. Probability
2. Bayesian State Estimation
3. The Error-State Extended Kalman Filter
4. Smooth Manifolds and Random Points
5. The Error-State EKF on Smooth Manifolds

Appendix A. Gaussian Identities

## Building

`latexmk -pdf main.tex`. Every push to `main` compiles the book with GitHub Actions, commits `esekf.pdf`, and publishes a release. Figures and numerical checks are in `code/` (`python3 code/ch1.py`).

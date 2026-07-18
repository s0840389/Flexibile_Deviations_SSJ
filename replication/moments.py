"""Shared moment helpers: MA representation, shock backing-out, simulation.

These functions are used by more than one figure script (the forecast-error
local projections, the RMSE figure and the ACF figure).  They translate a
solved model Jacobian ``G`` and its estimated shock standard deviations into

  * ``GetM``            – the moving-average (impulse-response) representation of
                          the observables to the seven structural shocks;
  * ``back_out_shocks`` – the maximum-likelihood shock paths that rationalise the
                          observed data given that MA representation;
  * ``sim_adam_fe``     – a simulated inflation / survey-forecast panel used to
                          estimate model-implied forecast-error local projections.
"""
import copy

import numpy as np
import pandas as pd
from numba import njit

# construct_stacked_A builds the stacked (impulse-response) regressor matrix.
from toolkit.estimation import construct_stacked_A

# The seven structural shocks and their std-dev keys, in a fixed order.
_SHOCKS = [('eps_C', 'sigma_C'), ('eps_rp', 'sigma_rp'), ('eps_z', 'sigma_z'),
           ('eps_r', 'sigma_r'), ('eps_g', 'sigma_g'), ('eps_p', 'sigma_p'),
           ('eps_w', 'sigma_w')]


def GetM(G, ss, obs, T, glist, n_shocks=None):
    """Moving-average representation ``M[t, o, e]`` of the observables.

    ``M[t, o, e]`` is the response of observable ``o`` at horizon ``t`` to a unit
    innovation in shock ``e`` (scaled by that shock's estimated std dev).  Model
    outputs listed in ``glist`` are read directly; the rest are divided by their
    steady-state level (so they enter as percentage responses).  When ``obs`` has
    more than seven entries the two survey-expectation shocks are appended.
    """
    eps = np.zeros(T)
    eps[0] = 1.0
    ncol = len(obs) if n_shocks is None else n_shocks
    M = np.empty((T, len(obs), ncol))

    for i, o in enumerate(obs):
        denom = 1.0 if o in glist else ss[o]          # level variables -> pct
        for e, (shock, sig) in enumerate(_SHOCKS):
            M[:, i, e] = G[o][shock] @ eps * ss[sig] / denom
        if len(obs) > 7 and ncol > 7:                 # survey-expectation shocks
            M[:, i, 7] = G[o]['epsMich'] @ eps * ss['sigma_Mich'] / denom
            M[:, i, 8] = G[o]['epsSPF'] @ eps * ss['sigma_SPF'] / denom
    return M


def back_out_shocks(As, y, preperiods=0):
    """Least-squares shock paths that reproduce data ``y`` given IRFs ``As``.

    Returns (eps_hat, Ds, eps_hat_all):
        eps_hat      – (To, E) most-likely shock paths (pre-periods dropped);
        Ds           – (To, O, E) data decomposition by shock;
        eps_hat_all  – (To+preperiods, E) shock paths including the pre-periods
                       (pre-periods let slow-responding variables such as
                       investment be initialised without invertibility issues).
    """
    To, O = y.shape
    To_pre = To + preperiods
    A_full = construct_stacked_A(As, To=To_pre, To_out=To)
    eps_hat = np.linalg.lstsq(A_full, y.reshape(To * O), rcond=None)[0]
    eps_hat = eps_hat.reshape((To_pre, As.shape[2]))

    A_full = A_full.reshape((To, O, To_pre, As.shape[2]))
    Ds = np.sum(A_full * eps_hat, axis=2)

    eps_hat_all = copy.deepcopy(eps_hat)
    return eps_hat[preperiods:, :], Ds, eps_hat_all


@njit
def _sim_loop_njit(A, eps):
    """Convolve stacked IRFs ``A`` with the shock draws ``eps`` (numba-jitted)."""
    T_sim, n_obs, _, n_shocks = A.shape
    sim = np.zeros((T_sim, n_obs))
    for o in range(n_obs):
        for e in range(n_shocks):
            sim[:, o] += np.dot(A[:, o, :, e], eps[:, e])
    return sim


def sim_adam_fe(G, ss, glist, T_irf=400, T_sim=5000, seed=None):
    """Simulate inflation and survey-forecast series (Adam et al., JME 2024).

    Draws i.i.d. structural shocks, propagates them through the model's MA
    representation for [pi, pi4, CPISPF, CPIMICH], and returns a DataFrame with
    the simulated series and the two forecast errors (pi4 - forecast).
    """
    if seed is not None:
        np.random.seed(seed)

    obs = ['pi', 'pi4', 'CPISPF', 'CPIMICH']
    M = GetM(G, ss, obs, T_irf, glist, n_shocks=7)        # (T_irf, 4, 7)
    A = construct_stacked_A(M, T_sim, reshape=False)      # (T_sim, 4, T_sim, 7)

    eps = np.random.normal(size=(T_sim, 7))
    sim = _sim_loop_njit(A, eps)
    pi, pi4, cpispf, cpimich = sim[:, 0], sim[:, 1], sim[:, 2], sim[:, 3]
    return pd.DataFrame({'pi': pi, 'pi4': pi4, 'CPISPF': cpispf, 'CPIMICH': cpimich,
                         'FE_SPF': pi4 - cpispf, 'FE_MICH': pi4 - cpimich})


def lp_irf_nw(FE, pi_series, H=20, ci_z=1.645):
    """Local-projection IRF of forecast errors ``FE`` on lagged inflation, with
    Newey-West standard errors.  Returns a DataFrame (Horizon, Mean, CI Lower/Upper).
    """
    n = len(FE)
    means, lo, hi = (np.zeros(H + 1) for _ in range(3))
    for h in range(H + 1):
        y = FE[1 + h: 1 + h + n]
        x = pi_series[: n - h - 1]
        ok = ~(np.isnan(y) | np.isnan(x))
        y, x = y[ok], x[ok]
        Tr = len(x)
        if Tr < 4:
            continue
        xx = np.dot(x, x)
        beta = np.dot(x, y) / xx
        u = x * (y - beta * x)                             # score for the NW meat
        bw = max(1, int(np.floor(4 * (Tr / 100) ** 0.25)))
        Omega = np.dot(u, u)
        for k in range(1, bw + 1):
            Omega += 2 * (1 - k / (bw + 1)) * np.dot(u[k:], u[:Tr - k])
        se = np.sqrt(Omega) / abs(xx)
        means[h], lo[h], hi[h] = beta, beta - ci_z * se, beta + ci_z * se
    return pd.DataFrame({'Horizon': np.arange(H + 1), 'Mean': means,
                         'CI Lower': lo, 'CI Upper': hi})


def model_acf(M, obs_idx, max_lag=12):
    """Model-implied autocorrelation function of observable ``obs_idx`` from its
    MA representation ``M``."""
    m = M[:, obs_idx, :]
    var = np.sum(m ** 2)
    return np.array([np.sum(m[:len(m) - k, :] * m[k:, :]) / var
                     for k in range(max_lag + 1)])


def data_acf(y, max_lag=12):
    """Sample autocorrelation function of a data series ``y``."""
    y = y - np.mean(y)
    var = np.var(y)
    return np.array([np.mean(y[:len(y) - k] * y[k:]) / var
                     for k in range(max_lag + 1)])

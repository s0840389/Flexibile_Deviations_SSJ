"""Figure: impulse responses to a monetary-policy shock vs empirical IRFs.

Reproduces ``fig_irf_comparison.pdf`` (against Romer-Romer IRFs) and
``fig_irf_comparison_BS.pdf`` (against Bauer-Swanson IRFs).

Each figure overlays the four model regimes' responses of GDP, the price level
and the interest rate to a monetary-policy shock (normalised to a 25bp impact
rate rise) on the empirical target IRF with its confidence bands.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

from . import config

_REGIMES = [('RE', 'RE', 'grey', '--s'),
            ('behave', 'BE', 'red', '--^'),
            ('behave_est', 'BE (est)', 'green', '--d'),
            ('behave_est_noE', r'BE (est. ex $\mathbb{E}$)', 'purple', '--x')]


def _mp_shock(G):
    """Impulse vector normalising the monetary-policy shock to a 25bp impact rise
    in the (quarterly) policy rate."""
    eps = np.zeros(config.T)
    eps[0] = -0.25 ** 2 / G['i']['eps_r'][0, 0]
    return eps


def _plot_panels(ax, m, emp, emp_sd, titles, empirical_label):
    """Draw the three-panel (GDP, price level, interest rate) comparison."""
    n_emp = emp.shape[0]
    hor = 16
    epsr = {key: _mp_shock(m.G[key]) for key, *_ in _REGIMES}

    # Panel transforms: (column in empirical array, model series, transform).
    def gdp(G, e):   return G['Y']['eps_r'] @ e
    def price(G, e): return 100 * (np.cumprod(1 + G['pi']['eps_r'] @ e / 100) - 1)
    def rate(G, e):  return 4 * G['i']['eps_r'] @ e
    panels = [(1, gdp), (2, price), (0, rate)]

    for a, title, (col, fn) in zip(ax, titles, panels):
        for key, label, color, mk in _REGIMES:
            a.plot(fn(m.G[key], epsr[key]), mk, color=color, label=label,
                   lw=1.5, markersize=4)
        a.plot(emp[:n_emp, col], 'k-', label=empirical_label, lw=1.5)
        a.fill_between(range(n_emp), emp[:n_emp, col] + emp_sd[:n_emp, col],
                       emp[:n_emp, col] - emp_sd[:n_emp, col], alpha=0.3, color='grey')
        a.fill_between(range(n_emp),
                       emp[:n_emp, col] + emp_sd[:n_emp, col] * norm.ppf(0.95),
                       emp[:n_emp, col] - emp_sd[:n_emp, col] * norm.ppf(0.95),
                       alpha=0.1, color='grey')
        a.axhline(0, color='black', lw=0.5)
        a.set_xlim(0, hor)
        a.set_title(title)
    ax[0].legend(fontsize=9)


def make(m, savefig=True):
    """Build both IRF-comparison figures from solved models ``m``."""
    # --- Romer-Romer target -------------------------------------------------
    rr = pd.read_csv(config.DATA / 'IRF_RomerRomer_data.txt')
    # Column order i, Y, P, I, C, N, W, r reused by the panel index map [i,Y,P].
    rr_pts = rr[['i', 'Y', 'P']].to_numpy()
    rr_lo = rr[['i_lo', 'Y_lo', 'P_lo']].to_numpy()
    rr_hi = rr[['i_hi', 'Y_hi', 'P_hi']].to_numpy()
    # Convert reported 90% band to a 1-sd equivalent.
    rr_sd = 0.5 * (rr_hi - rr_lo) / norm.cdf(0.95) * norm.cdf(0.84)

    fig_rr, ax = plt.subplots(1, 3, figsize=(15, 5))
    _plot_panels(ax, m, rr_pts, rr_sd,
                 ['(a): GDP (pct)', '(b): Price Level (pct)', '(c): Interest Rate (pp)'],
                 'Empirical (RR)')
    fig_rr.tight_layout()

    # --- Bauer-Swanson target ----------------------------------------------
    bs = pd.read_csv(config.DATA / 'BSirfsq.csv')
    bs_pts = bs[['ffr', 'loggdp', 'pcdef']].to_numpy()
    bs_sd = np.abs(bs[['SD_ffr', 'SD_loggdp', 'SD_pcdef']].to_numpy())

    fig_bs, ax = plt.subplots(1, 3, figsize=(15, 5))
    _plot_panels(ax, m, bs_pts, bs_sd,
                 ['(d): GDP (pct)', '(e): Price Level (pct)', '(f): Interest Rate (pp)'],
                 'Empirical (BS)')
    fig_bs.tight_layout()

    if savefig:
        fig_rr.savefig(config.FIGDIR / 'fig_irf_comparison.pdf', bbox_inches='tight')
        fig_bs.savefig(config.FIGDIR / 'fig_irf_comparison_BS.pdf', bbox_inches='tight')
    print("  fig_irf_comparison.pdf, fig_irf_comparison_BS.pdf")
    return fig_rr, fig_bs
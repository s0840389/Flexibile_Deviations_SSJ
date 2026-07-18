"""Figures: model forecast errors (RMSE) and autocorrelation functions (ACF).

Reproduces ``fig_rmse_1.pdf`` and ``fig_acf_comparison.pdf``.

Both figures compare the four expectations regimes against the data across the
nine observables.  The RMSE figure backs the structural shocks out of the data
(from the seven-observable MA representation), then measures the h-step-ahead
forecasting RMSE implied by each model.  The ACF figure compares model-implied
autocorrelations (from the MA representation) with the sample autocorrelations.
"""
import numpy as np
import matplotlib.pyplot as plt

from . import config
from .moments import GetM, back_out_shocks, model_acf, data_acf
from toolkit.estimation import construct_stacked_A

# Regimes shown, with plot styles (key, label, colour, marker).
_REGIMES = [('RE', 'RE', 'grey', '--s'),
            ('behave', 'BE', 'red', '--^'),
            ('behave_est', 'BE (est)', 'green', '--d'),
            ('behave_est_noE', r'BE (est. ex $\mathbb{E}$)', 'purple', '--x')]

_TITLES = ['(a): Output (QoQ)', '(b): Consumption (QoQ)', '(c): Investment (QoQ)',
           '(d): Hours (pct)', '(e): Wages (QoQ)', '(f): Interest Rate (pp)',
           '(g): Inflation (pp)', '(h): Infl. Exp. SPF (pp)', '(i): Infl. Exp. Mich. (pp)']

_PREPERIODS = 1   # pre-period shock for slow-responding variables (e.g. investment)


def _rmse_data(A_full, eps_hat_all, data_obsin, preperiods, hrange=20, burnin=40):
    """h-step-ahead forecasting RMSE of a model given its backed-out shocks.

    For each observable and each forecast origin, the model is fed the shocks
    realised up to the origin, then rolled forward; the squared errors against
    the realised data are averaged (after a burn-in) to give the RMSE by horizon.
    """
    To, n_obs = data_obsin.shape
    n_shocks = eps_hat_all.shape[1]
    Tfe = To - hrange
    FE = np.zeros((n_obs, Tfe, hrange))

    for obsi in range(n_obs):
        for tt in range(Tfe):
            eps_tt = eps_hat_all.copy()
            eps_tt[tt + preperiods + 1:, :] = 0.0      # only shocks up to origin
            yhat = np.zeros(To + preperiods)
            for j in range(n_shocks):
                yhat += A_full[:, obsi, :, j] @ eps_tt[:, j]
            yhat[preperiods: tt + preperiods + 1] = data_obsin[: tt + 1, obsi]
            err = (yhat[tt + preperiods: tt + preperiods + hrange]
                   - data_obsin[tt: tt + hrange, obsi])
            FE[obsi, tt, :] = err ** 2

    return np.sqrt(np.mean(FE[:, burnin:, :], axis=1))


def _prepare(m, data):
    """Build the 9-observable MA representations, stacked IRF matrices and
    backed-out (zero-padded) shock paths for each regime."""
    data_obs = data['data_obs']
    output_obs, glist = data['output_obs'], data['glist']
    obs7 = output_obs[:7]
    data_obsin = data_obs[:, :7]
    To = data_obsin.shape[0]

    M9, A_full, eps9 = {}, {}, {}
    for key, *_ in _REGIMES:
        G, ss = m.G[key], m.ss[key]
        M7 = GetM(G, ss, obs7, config.T, glist)                 # 7 obs, 7 shocks
        M9[key] = GetM(G, ss, output_obs, config.T, glist)      # 9 obs, 9 shocks
        # Back out the seven structural shocks from the seven-observable data.
        _, _, eps_all = back_out_shocks(M7, data_obsin, preperiods=_PREPERIODS)
        # Stacked IRFs and shocks padded with two (zero) measurement-error shocks.
        A_full[key] = construct_stacked_A(M9[key], To + _PREPERIODS, reshape=False)
        eps9[key] = np.concatenate([eps_all, np.zeros((eps_all.shape[0], 2))], axis=1)
    return M9, A_full, eps9


def make_rmse(m, data, prep, savefig=True):
    """Build the RMSE-by-horizon figure (``fig_rmse_1.pdf``)."""
    _, A_full, eps9 = prep
    data_obs = data['data_obs']
    rmse = {key: _rmse_data(A_full[key], eps9[key], data_obs, _PREPERIODS)
            for key, *_ in _REGIMES}

    fig, ax = plt.subplots(3, 3, figsize=(15, 12))
    ax = ax.flatten()
    for i in range(9):
        for key, label, color, mk in _REGIMES:
            ax[i].plot(rmse[key][i, :], mk, color=color, label=label,
                       lw=1.5, markersize=4)
        ax[i].set_title(_TITLES[i])
        ax[i].set_xlabel('Horizon (quarters)')
        ax[i].set_ylabel('RMSE')
        ax[i].set_xlim(1, 16)
        ax[i].set_xticks(np.arange(1, 17, 2))
        if i == 0:
            ax[i].legend(fontsize=9)
    fig.tight_layout()
    if savefig:
        fig.savefig(config.FIGDIR / 'fig_rmse_1.pdf', bbox_inches='tight')
    print("  fig_rmse_1.pdf")
    return fig


def make_acf(m, data, prep, savefig=True, max_lag=100, hor_plot=24):
    """Build the autocorrelation-function comparison figure (``fig_acf_comparison.pdf``)."""
    M9, _, _ = prep
    data_obs, output_obs = data['data_obs'], data['output_obs']
    lags = np.arange(max_lag + 1)

    fig, ax = plt.subplots(3, 3, figsize=(15, 12))
    ax = ax.flatten()
    for i, title in enumerate(_TITLES):
        ax[i].plot(lags, data_acf(data_obs[:, i], max_lag), 'k-o', label='Data',
                   lw=2, markersize=4)
        for key, label, color, mk in _REGIMES:
            ax[i].plot(lags, model_acf(M9[key], i, max_lag), mk, color=color,
                       label=label, lw=1.5, markersize=4)
        ax[i].axhline(0, color='gray', lw=0.5, ls=':')
        ax[i].set_title(title)
        ax[i].set_xlabel('Lag (quarters)')
        ax[i].set_ylabel('ACF')
        ax[i].set_xticks(lags[::4])
        ax[i].set_xlim(0, hor_plot)
    ax[0].legend(fontsize=9)
    fig.tight_layout()
    if savefig:
        fig.savefig(config.FIGDIR / 'fig_acf_comparison.pdf', bbox_inches='tight')
    print("  fig_acf_comparison.pdf")
    return fig


def make(m, data, savefig=True):
    """Build both model-fit figures, sharing the backed-out-shock preparation."""
    prep = _prepare(m, data)
    make_rmse(m, data, prep, savefig=savefig)
    make_acf(m, data, prep, savefig=savefig)

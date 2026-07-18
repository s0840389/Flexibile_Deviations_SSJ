"""Figure: dynamic response of forecast errors to an inflation innovation.

Reproduces ``fig_lp_irf.pdf``.

Both in the data and in each model, we regress survey forecast errors on lagged
inflation at successive horizons (Adam-Matveev-Nagel style local projections).
The data panel uses the observed Michigan / SPF forecast errors; the model lines
use a long simulation of each solved model to compute the same projection.
"""
import numpy as np
import matplotlib.pyplot as plt

from . import config
from .moments import sim_adam_fe, lp_irf_nw


def _model_lp(G, ss, glist, H=20, T_sim=5000, seed=None):
    """Model-implied forecast-error local projections (Michigan and SPF)."""
    df = sim_adam_fe(G, ss, glist, T_irf=config.T, T_sim=T_sim, seed=seed)
    return {'mich': lp_irf_nw(df['FE_MICH'].values, df['pi'].values, H=H),
            'spf':  lp_irf_nw(df['FE_SPF'].values,  df['pi'].values, H=H)}


def make(m, data, savefig=True):
    """Build the forecast-error LP figure from solved models ``m`` and ``data``."""
    data_obs, glist = data['data_obs'], data['glist']

    # --- Empirical local projections ------------------------------------
    # Four-quarter inflation outturn pi4_t = pi_t + ... + pi_{t+3}.
    pi_outturn = np.zeros_like(data_obs[:, 6])
    pi_outturn[:-3] = (data_obs[0:-3, 6] + data_obs[1:-2, 6]
                       + data_obs[2:-1, 6] + data_obs[3:, 6])
    df_mich = lp_irf_nw(pi_outturn - data_obs[:, 8], data_obs[:, 6], H=20)
    df_spf = lp_irf_nw(pi_outturn - data_obs[:, 7], data_obs[:, 6], H=20)

    # --- Model local projections (T_sim matches the notebook per regime) --
    lp = {
        'RE':             _model_lp(m.G['RE'],             m.ss['RE'],             glist, T_sim=1000),
        'behave':         _model_lp(m.G['behave'],         m.ss['behave'],         glist, T_sim=5000),
        'behave_est':     _model_lp(m.G['behave_est'],     m.ss['behave_est'],     glist, T_sim=5000),
        'behave_est_noE': _model_lp(m.G['behave_est_noE'], m.ss['behave_est_noE'], glist, T_sim=5000),
    }

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    for a, emp in zip(ax, (df_mich, df_spf)):
        a.plot(emp['Horizon'], emp['Mean'], color='blue', lw=2, label='Data')
        a.fill_between(emp['Horizon'], emp['CI Lower'], emp['CI Upper'],
                       color='blue', alpha=0.3, label='90% CI')

    styles = [('RE', 'RE', 'grey', '--s'),
              ('behave', 'BE', 'red', '--^'),
              ('behave_est', 'BE (est)', 'green', '--d'),
              ('behave_est_noE', r'BE (est. ex $\mathbb{E}$)', 'purple', '--x')]
    for key, label, color, mk in styles:
        ax[0].plot(lp[key]['mich']['Horizon'], lp[key]['mich']['Mean'], mk,
                   color=color, label=label, lw=1.5, markersize=4)
        ax[1].plot(lp[key]['spf']['Horizon'], lp[key]['spf']['Mean'], mk,
                   color=color, label=label, lw=1.5, markersize=4)

    for a, title in zip(ax, ['(a): Michigan/households', '(b): SPF/professionals']):
        a.axhline(0, color='gray', lw=0.5, ls=':')
        a.set_xticks(np.arange(0, 21, 4))
        a.set_xlabel('Horizon (quarters)')
        a.set_title(title)
    ax[0].legend(fontsize=9)
    fig.tight_layout()

    if savefig:
        fig.savefig(config.FIGDIR / 'fig_lp_irf.pdf', bbox_inches='tight')
    print("  fig_lp_irf.pdf")
    return fig

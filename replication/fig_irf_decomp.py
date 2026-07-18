"""Figure: extrapolation contribution to a monetary-policy shock.

Reproduces ``fig_irfdecomp.pdf`` and ``fig_irfdecomp_est.pdf`` (the two stacked
panels of the "Extrapolation contribution" figure in the main text).

Each panel decomposes a variable's impulse response to a monetary-policy shock
into the part generated without extrapolation (blue) and the additional
contribution from extrapolation (red), with the total behavioural response
(dashed) and the rational-expectations response (dotted) overlaid.
"""
import numpy as np
import matplotlib.pyplot as plt

from . import config


def _panel_labels(labels, n):
    """Normalise a compact label spec ('a-d', 'e-h', or a list) to a list."""
    if labels is None:
        return [chr(ord('a') + i) for i in range(n)]
    if isinstance(labels, str):
        text = labels.replace(' ', '').lower()
        start, end = (text.split('-', 1) if '-' in text else (text[0], text[-1]))
        step = 1 if ord(end) >= ord(start) else -1
        parsed = [chr(c) for c in range(ord(start), ord(end) + step, step)]
    else:
        parsed = list(labels)
    if len(parsed) != n:
        raise ValueError(f"Expected {n} panel labels, got {len(parsed)}.")
    return parsed


def plot_irf_decomposition(G_full, G_noextrap, ss_calibrated, ss_mjmh,
                           shock_name, shock_size, T, G_RE,
                           panels=None, panel_labels=None,
                           xlim=20, figsize=(16, 4), savefig=None):
    """Stacked no-extrapolation vs extrapolation IRF decomposition.

    ``panels`` is a list of (var, title, annualise, level_var) tuples; when a
    ``level_var`` is given the response is expressed relative to that variable's
    steady-state level (i.e. as a percentage).
    """
    eps = np.zeros(T)
    eps[0] = shock_size
    sigma = ss_calibrated[shock_name.replace('eps_', 'sigma_')]

    if panels is None:
        panels = [
            ('Y',  'Output (pct)',        1, None),
            ('pi', 'Inflation (pp)',      4, None),
            ('i',  'Interest Rate (pp)',  4, None),
            ('I',  'Investment (pct)',    1, 'I'),
        ]
    labels = _panel_labels(panel_labels, len(panels))

    fig, axes = plt.subplots(1, len(panels), figsize=figsize)
    x = np.arange(T)

    for ax, (var, title, annualise, level_var), lab in zip(axes, panels, labels):
        scale = sigma * annualise
        if level_var is not None:
            scale = scale / ss_mjmh[level_var]

        irf_full = G_full[var][shock_name] @ eps * scale
        irf_noextrap = G_noextrap[var][shock_name] @ eps * scale
        extrap = irf_full - irf_noextrap

        # Stack positive and negative parts separately so the fills read cleanly.
        ne_pos, ne_neg = np.maximum(irf_noextrap, 0), np.minimum(irf_noextrap, 0)
        ex_pos, ex_neg = np.maximum(extrap, 0), np.minimum(extrap, 0)
        ax.fill_between(x, 0, ne_pos, alpha=0.6, color='blue', label='No extrapolation')
        ax.fill_between(x, ne_pos, ne_pos + ex_pos, alpha=0.6, color='red',
                        label='Extrapolation contribution')
        ax.fill_between(x, 0, ne_neg, alpha=0.6, color='blue')
        ax.fill_between(x, ne_neg, ne_neg + ex_neg, alpha=0.6, color='red')

        ax.plot(x, irf_full, color='black', lw=1.5, ls='--', label='Total')
        ax.plot(x, G_RE[var][shock_name] @ eps * scale, color='black', lw=1.5,
                ls=':', label='RE')

        title = title.split('):', 1)[-1].strip()
        ax.axhline(0, color='black', lw=0.5)
        ax.set_xlabel('Quarters')
        ax.set_title(f'({lab}): {title}')
        ax.set_xlim(0, xlim)
        ax.set_xticks(np.arange(0, xlim + 1, 4))

    axes[0].legend()
    fig.tight_layout()
    if savefig is not None:
        fig.savefig(savefig, bbox_inches='tight')
    return fig


def make(m, savefig=True):
    """Build both decomposition panels from a solved :class:`Models` ``m``."""
    T = config.T

    # Panel (a)-(d): fixed-behavioural model, monetary shock scaled to match the
    # calibration used in the paper.
    fig1 = plot_irf_decomposition(
        m.G['behave'], m.G['behave_noextrap'], m.ss['behave'], m.ss0_mjmh,
        shock_name='eps_r', shock_size=-m.ss['behave']['sigma_r'] * 0.88, T=T,
        G_RE=m.G['RE'],
        savefig=(config.FIGDIR / 'fig_irfdecomp.pdf') if savefig else None)

    # Panel (e)-(h): estimated-behavioural model.
    fig2 = plot_irf_decomposition(
        m.G['behave_est'], m.G['behave_est_noextrap'], m.ss['behave_est'],
        m.ss0_mjmh, shock_name='eps_r', shock_size=-m.ss['behave_est']['sigma_r'],
        T=T, G_RE=m.G['RE'], panel_labels='e-h',
        savefig=(config.FIGDIR / 'fig_irfdecomp_est.pdf') if savefig else None)

    print("  fig_irfdecomp.pdf, fig_irfdecomp_est.pdf")
    return fig1, fig2

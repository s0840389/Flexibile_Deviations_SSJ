"""Figure: dynamic overshooting with a hump-shaped impulse response.

Reproduces ``Exercises/dynamic_overshooting.pdf`` (Figure 1 in the main text).

The forecast-error objects follow the paper.  For an outturn impulse response
``m = {m_s}`` (unit shock at s=0), inattention ``theta`` in (0,1) and
extrapolation strength ``|gamma|``, the k-period-ahead forecast error splits as

    h^u_{t,t+k} = theta**(t+1) * m_{t+k}                      (stickiness)
    h^o_{t,t+k} = |gamma| (1-theta) sum_{j<=t} theta^{t-j} m_j (extrapolation)
    h_{t,t+k}   = h^u - h^o

The figure shows, for a hump-shaped outturn IRF, how the total forecast error
undershoots on impact and then overshoots (crosses zero from above) at an
interior horizon.
"""
import numpy as np
import matplotlib.pyplot as plt

from . import config

# Panel/simulation constants (as in the original exercise notebook).
T, K = 80, 4          # IRF length and forecast horizon (quarters)


def irf_hump_repeated(rho, b, T=T):
    """Repeated-root AR(2) hump: m_t = (1 + b t) rho^t (b>0).

    Positive impact, rises then falls, with dominant decay rate ``rho``.
    """
    t = np.arange(T)
    return (1.0 + b * t) * rho ** t


def fe_components(m, theta, gamma_abs, k=K):
    """Return (t, h^u, h^o, h): the stickiness, extrapolation and total
    k-period-ahead forecast-error paths for outturn IRF ``m``."""
    m = np.asarray(m, float)
    Tt = len(m) - k
    t = np.arange(Tt)
    h_u = theta ** (t + 1) * m[t + k]
    S = np.empty(Tt)
    acc = 0.0
    for tt in range(Tt):                 # recursion  S_t = theta S_{t-1} + m_t
        acc = theta * acc + m[tt]
        S[tt] = acc
    h_o = gamma_abs * (1.0 - theta) * S
    return t, h_u, h_o, h_u - h_o


def classify(h, tol=1e-9):
    """Realised overshooting regime of a forecast-error path ``h``."""
    if np.min(h) >= -tol:
        return "none"
    return "dynamic" if h[0] > tol else "on_impact"


def make(savefig=True):
    """Build the two-panel dynamic-overshooting figure."""
    # Hump-shaped outturn IRF and a stickiness/extrapolation calibration that
    # yields the dynamic-overshooting (undershoot-then-overshoot) pattern.
    m = irf_hump_repeated(0.90, 0.4)
    theta, gamma_abs = 0.8, 0.10
    t, h_u, h_o, h = fe_components(m, theta, gamma_abs, k=K)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))

    # (a) the outturn impulse response
    ax[0].plot(np.arange(T), m, color="0.3")
    ax[0].axhline(0, color="k", lw=.6)
    ax[0].set_title(r"(a): Hump-shaped outturn IRF, $\rho=0.9$ , $b=0.8$")
    ax[0].set_xlabel("horizon $t$")
    ax[0].set_xlim(0, 40)

    # (b) the forecast-error decomposition
    ax[1].axhline(0, color="k", lw=.6)
    ax[1].plot(t, h_u, color="tab:blue", lw=2, label=r"$h^u$ (stickiness)")
    ax[1].plot(t, h_o, color="tab:red", lw=2, label=r"$h^o$ (extrapolation)")
    ax[1].plot(t, h, color="k", lw=2.2, label=r"$h$ (total)")
    crossings = np.where(np.diff(np.sign(h)) != 0)[0]
    if len(crossings):
        ax[1].axvline(crossings[0], color="0.5", ls="--", lw=1)
    ax[1].set_title(rf"(b): Forecast error(k=4), $\theta={theta},\ |\gamma|={gamma_abs}$")
    ax[1].set_xlabel("time $t$")
    ax[1].set_xlim(0, 40)
    ax[1].legend(frameon=False)

    fig.tight_layout()
    if savefig:
        fig.savefig(config.FIGDIR / "dynamic_overshooting.pdf", bbox_inches="tight")
    print(f"  dynamic_overshooting.pdf  (realised regime: {classify(h)})")
    return fig

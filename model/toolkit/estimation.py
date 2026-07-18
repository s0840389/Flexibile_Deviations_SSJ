import numpy as np
import scipy.linalg as linalg
from numba import njit
import matplotlib.pyplot as plt

'''Part 1: compute covariances at all lags and log likelihood'''


def all_covariances(M, sigmas):
    """Use Fast Fourier Transform to compute covariance function between O vars up to T-1 lags.

    See equation (108) in appendix B.5 of paper for details.

    Parameters
    ----------
    M      : array (T*O*Z), stacked impulse responses of nO variables to nZ shocks (MA(T-1) representation) 
    sigmas : array (Z), standard deviations of shocks

    Returns
    ----------
    Sigma : array (T*O*O), covariance function between O variables for 0, ..., T-1 lags
    """
    T = M.shape[0]
    dft = np.fft.rfftn(M, s=(2 * T - 2,), axes=(0,))
    total = (dft.conjugate() * sigmas**2) @ dft.swapaxes(1, 2)
    return np.fft.irfftn(total, s=(2 * T - 2,), axes=(0,))[:T]


def log_likelihood(Y, Sigma, sigma_measurement=None):
    """Given second moments, compute log-likelihood of data Y.

    Parameters
    ----------
    Y       : array (Tobs*O)
                stacked data for O observables over Tobs periods
    Sigma   : array (T*O*O)
                covariance between observables in model for 0, ... , T lags (e.g. from all_covariances)
    sigma_measurement : [optional] array (O)
                            std of measurement error for each observable, assumed zero if not provided

    Returns
    ----------
    L : scalar, log-likelihood
    """
    Tobs, nO = Y.shape
    if sigma_measurement is None:
        sigma_measurement = np.zeros(nO)
    V = build_full_covariance_matrix(Sigma, sigma_measurement, Tobs)
    y = Y.ravel()
    return log_likelihood_formula(y, V)


'''Part 2: helper functions'''


def log_likelihood_formula(y, V):
    """Implements multivariate normal log-likelihood formula using Cholesky with data vector y and variance V.
       Calculates -log det(V)/2 - y'V^(-1)y/2
    """
    V_factored = linalg.cho_factor(V)
    quadratic_form = np.dot(y, linalg.cho_solve(V_factored, y))
    log_determinant = 2*np.sum(np.log(np.diag(V_factored[0])))
    return -(log_determinant + quadratic_form) / 2


@njit
def build_full_covariance_matrix(Sigma, sigma_measurement, Tobs):
    """Takes in T*O*O array Sigma with covariances at each lag t,
    assembles them into (Tobs*O)*(Tobs*O) matrix of covariances, including measurement errors.
    """
    T, O, O = Sigma.shape
    V = np.empty((Tobs, O, Tobs, O))
    for t1 in range(Tobs):
        for t2 in range(Tobs):
            if abs(t1-t2) >= T:
                V[t1, :, t2, :] = np.zeros((O, O))
            else:
                if t1 < t2:
                    V[t1, : , t2, :] = Sigma[t2-t1, :, :]
                elif t1 > t2:
                    V[t1, : , t2, :] = Sigma[t1-t2, :, :].T
                else:
                    # want exactly symmetric
                    V[t1, :, t2, :] = (np.diag(sigma_measurement**2) + (Sigma[0, :, :]+Sigma[0, :, :].T)/2)
    return V.reshape((Tobs*O, Tobs*O))

def back_out_shocks(As, y, sigma_e=None, sigma_o=None, preperiods=0):
    """Calculates most likely shock paths if As is true set of IRFs

    Parameters
    ----------
    As : array (Tm*O*E) giving the O*E matrix mapping shocks to observables at each of Tm lags in the MA(infty),
            e.g. As[6, 3, 5] gives the impact of shock 5, 6 periods ago, on observable 3 today
    y : array (To*O) giving the data (already assumed to be demeaned, though no correction is made for this in the log-likelihood)
            each of the To rows t is the vector of observables at date t (earliest should be listed first)
    sigma_e : [optional] array (E) giving sd of each shock e, assumed to be 1 if not provided
    sigma_o : [optional] array (O) giving sd of iid measurement error for each observable o, assumed to be 0 if not provided
    preperiods : [optional] integer number of pre-periods during which we allow for shocks too. This is suggested to be at
            least 1 in models where some variables (e.g. investment) only respond with a 1 period lag.
            (Otherwise there can be invertibility issues)

    Returns
    ----------
    eps_hat : array (To*E) giving most likely path of all shocks
    Ds : array (To*O*E) giving the level of each observed data series that is accounted for by each shock
    """
    # Step 1: Rescale As any y
    To, Oy = y.shape
    Tm, O, E = As.shape
    assert Oy == O
    To_with_pre = To + preperiods

    A_full = construct_stacked_A(As, To=To_with_pre, To_out=To, sigma_e=sigma_e, sigma_o=sigma_o)
    if sigma_o is not None:
        y = y / sigma_o
    y = y.reshape(To*O)

    # Step 2: Solve OLS
    eps_hat = np.linalg.lstsq(A_full, y, rcond=None)[0]  # this is To*E x 1 dimensional array
    eps_hat = eps_hat.reshape((To_with_pre, E))

    # Step 3: Decompose data
    for e in range(E):
        A_full = A_full.reshape((To,O,To_with_pre,E))
        Ds = np.sum(A_full * eps_hat,axis=2)

    # Cut away pre periods from eps_hat
    eps_hat = eps_hat[preperiods:, :]

    return eps_hat, Ds


def construct_stacked_A(As, To, To_out=None, sigma_e=None, sigma_o=None, reshape=True, long=False):
    Tm, O, E = As.shape

    # how long should the IRFs be that we stack in A_full?
    if To_out is None:
        To_out = To
    if long:
        To_out = To + Tm  # store even the last shock's IRF in full!

    # allocate memory for A_full
    A_full = np.zeros((To_out, O, To, E))

    for o in range(O):
        for itshock in range(To):
            # if To > To_out, allow the first To - To_out shocks to happen before the To_out time periods
            if To <= To_out:
                iA_full = itshock
                iAs = 0

                shock_length = min(Tm, To_out - iA_full)
            else:
                # this would be the correct start time of the shock
                iA_full = itshock - (To - To_out)

                # since it can be negative, only start IRFs at later date
                iAs = - min(iA_full, 0)

                # correct iA_full by that date
                iA_full += - min(iA_full, 0)

                shock_length = min(Tm, To_out - iA_full)

            for e in range(E):
                A_full[iA_full:iA_full + shock_length, o, itshock, e] = As[iAs:iAs + shock_length, o, e]
                if sigma_e is not None:
                    A_full[iA_full:iA_full + shock_length, o, itshock, e] *= sigma_e[e]
                if sigma_o is not None:
                    A_full[iA_full:iA_full + shock_length, o, itshock, e] /= sigma_o[o]
    if reshape:
        A_full = A_full.reshape((To_out * O, To * E))
    return A_full

def plot_impulses(dict_of_impulsedicts, labels, series, dims, xlabel='Quarters', T=None, **kwargs):
    plt.figure(**kwargs)
    for i, name in enumerate(series):
        plt.subplot(*dims, i+1)
        for k, impulse_dict in dict_of_impulsedicts.items():
            plt.plot(impulse_dict.get(name)[:T], label=labels[k])
        plt.title(name)
        plt.xlabel(xlabel)
        plt.axhline(y=0, color='#808080', linestyle=':')
        if i == 0:
            plt.legend()
    plt.tight_layout()

def plot_decomp(D, shock_vars, model_observables, dt_est=None, xaxis=None, figsize=(12, 10), ncols=3):
    """
    Plot stacked contributions of shocks per variable. If dt_est is provided, overlay the total series in solid black.
    The last subplot is a legend.

    Parameters
    ----------
    D : array (T, n_vars, n_shocks)
        Contribution of each shock to each variable at each time.
    shock_vars : list[str] (n_shocks)
        Names of shocks (legend entries).
    model_observables : list[str] (n_vars)
        Names of variables (subplot titles).
    dt_est : array (T, n_vars), optional
        Total value per variable at each time (sum across shocks should equal this). If None, no solid black line is plotted.
    xaxis : array-like (T), optional
        X-axis values (e.g., dates). If None, uses np.arange(T).
    figsize : tuple, optional
        Figure size.
    ncols : int, optional
        Number of columns of subplots (legend uses the last slot).

    Returns
    -------
    fig, axes : matplotlib Figure and Axes array
    """
    import math
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    T, n_vars, n_shocks = D.shape
    if dt_est is not None:
        assert dt_est.shape == (T, n_vars), "dt_est must have shape (T, n_vars) when provided"
    assert len(model_observables) == n_vars, "model_observables length must equal n_vars"
    assert len(shock_vars) == n_shocks, "shock_vars length must equal n_shocks"

    total_subplots = n_vars + 1  # +1 for legend
    ncols = max(1, min(ncols, total_subplots))
    nrows = math.ceil(total_subplots / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes_flat = axes.ravel()

    x = np.arange(T) if xaxis is None else np.asarray(xaxis)

    for v in range(n_vars):
        ax = axes_flat[v]

        pos_baseline = np.zeros(T)
        neg_baseline = np.zeros(T)
        for s in range(n_shocks):
            contrib = D[:, v, s]
            pos = np.maximum(contrib, 0.0)
            neg = np.minimum(contrib, 0.0)
            # Mask regions where no fill is needed (lower == upper)
            pos_lower = np.where(pos == 0, np.nan, pos_baseline)
            pos_upper = np.where(pos == 0, np.nan, pos_baseline + pos)
            neg_lower = np.where(neg == 0, np.nan, neg_baseline)
            neg_upper = np.where(neg == 0, np.nan, neg_baseline + neg)
            # positive stack
            ax.fill_between(x, pos_lower, pos_upper, color=f'C{s}', alpha=1, label=shock_vars[s])
            pos_baseline = pos_baseline + pos
            # negative stack (below zero)
            ax.fill_between(x, neg_lower, neg_upper, color=f'C{s}', alpha=1)
            neg_baseline = neg_baseline + neg

        # Overlay total series (solid black) only if provided
        if dt_est is not None:
            ax.plot(x, dt_est[:, v], color='black', linewidth=1.5, label='Total')

        # X ticks formatting if xaxis provided
        if xaxis is not None:
            ax.tick_params(axis='x', labelrotation=45)

        ax.set_title(model_observables[v])
        ax.grid(True, alpha=0.3)

    # Legend subplot
    legend_ax = axes_flat[n_vars]
    legend_ax.axis('off')
    shock_handles = [Patch(facecolor=f'C{s}', edgecolor='none', alpha=1, label=shock_vars[s]) for s in range(n_shocks)]
    if dt_est is not None:
        total_handle = Line2D([0], [0], color='black', lw=1.5, label='Total')
        legend_ax.legend([total_handle] + shock_handles,
                         [h.get_label() for h in [total_handle] + shock_handles],
                         loc='center', ncol=1, framealpha=1)
    else:
        legend_ax.legend(shock_handles,
                         [h.get_label() for h in shock_handles],
                         loc='center', ncol=1, framealpha=1)

    # Hide unused axes
    for i in range(n_vars + 1, nrows * ncols):
        axes_flat[i].axis('off')

    fig.tight_layout()

def compute_recursive_mean(para_sim):
    """
    Compute recursive mean across simulations.

    Parameters
    ----------
    para_sim : array (n_params x n_draws)
        Simulated parameter paths after burn-in.

    Returns
    -------
    rmean : array (n_params x n_draws)
        Recursive mean per parameter over draws.
    """
    n_params, n_draws = para_sim.shape
    rmean = np.zeros((n_params, n_draws))
    for i in range(n_draws):
        rmean[:, i] = np.mean(para_sim[:, :i + 1], axis=1)
    return rmean


def compute_kernel_density(para_sim):
    """
    Compute kernel density for each parameter over a common support grid.

    Parameters
    ----------
    para_sim : array (n_params x n_draws)
        Simulated parameter paths after burn-in.

    Returns
    -------
    kernel_support : array (n_params x n_support)
        Common support grid repeated per parameter.
    kernel_density : array (n_params x n_support)
        KDE densities evaluated on the common support per parameter.
    """
    import statsmodels.api as sm

    # Base support from first parameter
    kde0 = sm.nonparametric.KDEUnivariate(para_sim[0])
    kde0.fit()
    support = kde0.support
    n_params = para_sim.shape[0]
    kernel_support = np.tile(support, (n_params, 1))
    kernel_density = np.zeros((n_params, support.shape[0]))
    kernel_density[0] = kde0.density

    # Compute KDE for each parameter and interpolate onto common support if needed
    for i in range(1, n_params):
        kde = sm.nonparametric.KDEUnivariate(para_sim[i])
        kde.fit()
        if kde.support.shape[0] == support.shape[0] and np.allclose(kde.support, support):
            kernel_density[i] = kde.density
        else:
            kernel_density[i] = np.interp(support, kde.support, kde.density)

    return kernel_support, kernel_density
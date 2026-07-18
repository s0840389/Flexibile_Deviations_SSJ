

"""
Random Walk Metropolis-Hastings (RWMH) Sampler for DSGE Model Estimation

This module provides functions for:
1. RWMH sampling to explore the posterior distribution
2. Adaptive scaling of the proposal covariance
3. Mode-finding and posterior statistics
"""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, uniform, invgamma, gamma, beta
import warnings
from matplotlib import pyplot as plt

def rwmh_sampler(log_posterior_fn, theta0, n_draws, proposal_cov, 
                 burn_in=0.5, adapt_cov=True, adapt_interval=500,
                 target_acceptance=0.234, verbose=True, seed=None):
    """
    Random Walk Metropolis-Hastings sampler.
    
    Parameters
    ----------
    log_posterior_fn : callable
        Function that returns the log posterior (or negative log posterior).
        Should return a scalar. If your LL_DSGE returns -LL, pass it directly.
    theta0 : array-like
        Initial parameter vector (n_params,)
    n_draws : int
        Total number of MCMC draws (including burn-in)
    proposal_cov : array-like
        Initial proposal covariance matrix (n_params, n_params)
    burn_in : float
        Fraction of draws to discard as burn-in (default 0.5)
    adapt_cov : bool
        Whether to adapt the proposal covariance during burn-in
    adapt_interval : int
        Number of draws between covariance adaptations
    target_acceptance : float
        Target acceptance rate (0.234 is optimal for high dimensions)
    verbose : bool
        Whether to print progress updates
    seed : int, optional
        Random seed for reproducibility
        
    Returns
    -------
    results : dict
        Dictionary containing:
        - 'chain': Full MCMC chain (n_draws, n_params)
        - 'posterior_chain': Post burn-in chain
        - 'log_posterior': Log posterior values for each draw
        - 'acceptance_rate': Overall acceptance rate
        - 'mode': Posterior mode (highest posterior draw)
        - 'mean': Posterior mean
        - 'std': Posterior standard deviations
        - 'cov': Posterior covariance matrix
        - 'quantiles': 5%, 50%, 95% quantiles
    """
    if seed is not None:
        np.random.seed(seed)
    
    n_params = len(theta0)
    n_burn = int(burn_in * n_draws)
    
    # Initialize storage
    chain = np.zeros((n_draws, n_params))
    log_post_chain = np.zeros(n_draws)
    
    # Current state
    theta_current = np.array(theta0, dtype=float)
    
    # Evaluate initial log posterior
    # Note: If LL_DSGE returns -LL, we need to negate it for proper MCMC
    try:
        log_post_current = -log_posterior_fn(theta_current)  # Negate if function returns -LL
    except Exception as e:
        raise ValueError(f"Error evaluating log posterior at initial point: {e}")
    
    if not np.isfinite(log_post_current):
        raise ValueError("Initial parameter vector has non-finite log posterior. "
                        "Please provide a valid starting point.")
    
    # Proposal covariance and scaling
    prop_cov = np.array(proposal_cov, dtype=float)
    scale = 2.38**2 / n_params  # Optimal scaling factor
    
    # Tracking
    n_accepted = 0
    acceptance_history = []
    
    if verbose:
        print("=" * 60)
        print("Random Walk Metropolis-Hastings Sampler")
        print("=" * 60)
        print(f"Number of parameters: {n_params}")
        print(f"Total draws: {n_draws}")
        print(f"Burn-in: {n_burn} ({burn_in*100:.0f}%)")
        print(f"Target acceptance rate: {target_acceptance:.3f}")
        print("=" * 60)
    
    for i in range(n_draws):
        # Propose new state
        try:
            theta_proposed = theta_current + np.random.multivariate_normal(
                np.zeros(n_params), scale * prop_cov
            )
        except np.linalg.LinAlgError:
            # If covariance is singular, add small diagonal
            prop_cov_reg = prop_cov + 1e-6 * np.eye(n_params)
            theta_proposed = theta_current + np.random.multivariate_normal(
                np.zeros(n_params), scale * prop_cov_reg
            )
        
        # Evaluate log posterior at proposed state
        try:
            log_post_proposed = -log_posterior_fn(theta_proposed)
        except Exception:
            log_post_proposed = -np.inf
        
        # Acceptance probability
        if np.isfinite(log_post_proposed):
            log_alpha = log_post_proposed - log_post_current
            alpha = min(1.0, np.exp(log_alpha))
        else:
            alpha = 0.0
        
        #print(theta_proposed)
        #print(log_post_current)
        #print(log_post_proposed)
        #print(alpha)

        # Accept/reject
        if np.random.uniform() < alpha:
            theta_current = theta_proposed
            log_post_current = log_post_proposed
            n_accepted += 1
        
        # Store
        chain[i] = theta_current
        log_post_chain[i] = log_post_current
        
        # Adaptive scaling during burn-in
        if adapt_cov and i > 0 and i < n_burn and i % adapt_interval == 0:
            recent_rate = n_accepted / (i + 1)
            acceptance_history.append(recent_rate)
            
            # Adjust scale
            if recent_rate < target_acceptance - 0.05:
                scale *= 0.9
            elif recent_rate > target_acceptance + 0.05:
                scale *= 1.1
            
            # Update proposal covariance using chain history
            if i > 2 * n_params:
                prop_cov = np.cov(chain[:i].T) + 1e-6 * np.eye(n_params)
            
            if verbose and i % (5 * adapt_interval) == 0:
                print(f"  Draw {i:6d}/{n_draws}: acceptance = {recent_rate:.3f}, scale = {scale:.4f}")
    
    # Final acceptance rate
    acceptance_rate = n_accepted / n_draws
    
    # Post burn-in chain
    posterior_chain = chain[n_burn:]
    posterior_log_post = log_post_chain[n_burn:]
    
    # Compute statistics
    mode_idx = np.argmax(posterior_log_post)
    mode = posterior_chain[mode_idx]
    
    mean = np.mean(posterior_chain, axis=0)
    std = np.std(posterior_chain, axis=0)
    cov = np.cov(posterior_chain.T)
    
    quantiles = np.percentile(posterior_chain, [5, 50, 95], axis=0)
    
    if verbose:
        print("=" * 60)
        print("MCMC Complete")
        print(f"Final acceptance rate: {acceptance_rate:.3f}")
        print(f"Effective post burn-in draws: {len(posterior_chain)}")
        print("=" * 60)
    
    return {
        'chain': chain,
        'posterior_chain': posterior_chain,
        'log_posterior': log_post_chain,
        'acceptance_rate': acceptance_rate,
        'mode': mode,
        'mode_log_posterior': posterior_log_post[mode_idx],
        'mean': mean,
        'std': std,
        'cov': cov,
        'quantiles': quantiles,
        'scale': scale,
        'proposal_cov': prop_cov
    }


def estimate_hessian_inverse(log_posterior_fn, theta, eps=1e-5):
    """
    Estimate inverse Hessian at theta using finite differences.
    
    Parameters
    ----------
    log_posterior_fn : callable
        Function returning negative log posterior
    theta : array-like
        Point at which to evaluate Hessian
    eps : float
        Step size for finite differences
        
    Returns
    -------
    hess_inv : ndarray
        Estimated inverse Hessian matrix
    """
    n = len(theta)
    hess = np.zeros((n, n))
    f0 = log_posterior_fn(theta)
    
    for i in range(n):
        for j in range(i, n):
            theta_pp = theta.copy()
            theta_pm = theta.copy()
            theta_mp = theta.copy()
            theta_mm = theta.copy()
            
            theta_pp[i] += eps
            theta_pp[j] += eps
            theta_pm[i] += eps
            theta_pm[j] -= eps
            theta_mp[i] -= eps
            theta_mp[j] += eps
            theta_mm[i] -= eps
            theta_mm[j] -= eps
            
            try:
                f_pp = log_posterior_fn(theta_pp)
                f_pm = log_posterior_fn(theta_pm)
                f_mp = log_posterior_fn(theta_mp)
                f_mm = log_posterior_fn(theta_mm)
                
                hess[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4 * eps**2)
                hess[j, i] = hess[i, j]
            except Exception:
                hess[i, j] = 0
                hess[j, i] = 0
    
    # Ensure positive definiteness
    try:
        eigvals, eigvecs = np.linalg.eigh(hess)
        eigvals = np.maximum(eigvals, 1e-6)
        hess = eigvecs @ np.diag(eigvals) @ eigvecs.T
        hess_inv = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        hess_inv = np.eye(n) * 0.01
    
    return hess_inv


def get_initial_proposal_cov(theta0, prior_stds=None, scale=0.1):
    """
    Generate initial proposal covariance matrix.
    
    Parameters
    ----------
    theta0 : array-like
        Initial parameter vector
    prior_stds : array-like, optional
        Prior standard deviations for each parameter
    scale : float
        Scaling factor for proposal variance
        
    Returns
    -------
    prop_cov : ndarray
        Initial proposal covariance matrix
    """
    n = len(theta0)
    
    if prior_stds is not None:
        return np.diag((scale * np.array(prior_stds))**2)
    else:
        # Use fraction of parameter values
        stds = scale * np.abs(theta0)
        stds[stds < 1e-6] = 0.01  # Avoid zero variance
        return np.diag(stds**2)


def compute_convergence_diagnostics(chain, n_chains=2):
    """
    Compute basic convergence diagnostics.
    
    Parameters
    ----------
    chain : ndarray
        MCMC chain (n_draws, n_params)
    n_chains : int
        Number of sub-chains to split into for Gelman-Rubin diagnostic
        
    Returns
    -------
    diagnostics : dict
        Dictionary with convergence statistics
    """
    n_draws, n_params = chain.shape
    
    # Split chain for Gelman-Rubin
    chain_length = n_draws // n_chains
    chains = [chain[i*chain_length:(i+1)*chain_length] for i in range(n_chains)]
    
    # Gelman-Rubin R-hat
    r_hat = np.zeros(n_params)
    for j in range(n_params):
        chain_means = [c[:, j].mean() for c in chains]
        chain_vars = [c[:, j].var() for c in chains]
        
        overall_mean = np.mean(chain_means)
        B = chain_length * np.var(chain_means, ddof=1)  # Between-chain variance
        W = np.mean(chain_vars)  # Within-chain variance
        
        var_est = (1 - 1/chain_length) * W + B / chain_length
        r_hat[j] = np.sqrt(var_est / W) if W > 0 else np.nan
    
    # Effective sample size (simple estimate)
    def autocorr(x, lag):
        n = len(x)
        x_mean = x.mean()
        return np.sum((x[:n-lag] - x_mean) * (x[lag:] - x_mean)) / np.sum((x - x_mean)**2)
    
    ess = np.zeros(n_params)
    for j in range(n_params):
        rho_sum = 0
        for lag in range(1, min(100, n_draws // 2)):
            rho = autocorr(chain[:, j], lag)
            if rho < 0.05:
                break
            rho_sum += rho
        ess[j] = n_draws / (1 + 2 * rho_sum)
    
    return {
        'r_hat': r_hat,
        'ess': ess,
        'converged': np.all(r_hat < 1.1)
    }


def print_estimation_results(results, param_names=None):
    """
    Print formatted estimation results.
    
    Parameters
    ----------
    results : dict
        Output from rwmh_sampler
    param_names : list, optional
        Names for each parameter
    """
    n_params = len(results['mean'])
    
    if param_names is None:
        param_names = [f'theta_{i}' for i in range(n_params)]
    
    print("\n" + "=" * 80)
    print("POSTERIOR ESTIMATION RESULTS")
    print("=" * 80)
    print(f"{'Parameter':<15} {'Mode':>12} {'Mean':>12} {'Std':>12} {'5%':>12} {'95%':>12}")
    print("-" * 80)
    
    for i, name in enumerate(param_names):
        print(f"{name:<15} {results['mode'][i]:>12.4f} {results['mean'][i]:>12.4f} "
              f"{results['std'][i]:>12.4f} {results['quantiles'][0, i]:>12.4f} "
              f"{results['quantiles'][2, i]:>12.4f}")
    
    print("-" * 80)
    print(f"Acceptance rate: {results['acceptance_rate']:.3f}")
    print(f"Mode log-posterior: {results['mode_log_posterior']:.2f}")
    print("=" * 80)

def make_latex_estimation_table(results, param_names=None, mode_alt1=None, mode_alt2=None,
                                 col_names=None, filename=None, caption=None, label=None,
                                 section_separators=None,
                                 prior_dists=None, prior_args1=None, prior_args2=None):
    """
    Create a LaTeX table with estimation results in the same format as print_estimation_results.
    
    Parameters
    ----------
    results : dict
        Output from rwmh_sampler (baseline model)
    param_names : list, optional
        Names for each parameter
    mode_alt1 : array-like, optional
        Modal parameter values for alternative model 1 (just the parameter array)
    mode_alt2 : array-like, optional
        Modal parameter values for alternative model 2 (just the parameter array)
    col_names : list, optional
        Column names for baseline and alternative models. 
        Default is ['Baseline', 'Model 2', 'Model 3']
    filename : str, optional
        If provided, saves the table to this file
    caption : str, optional
        LaTeX table caption
    label : str, optional
        LaTeX table label for referencing
    section_separators : list of tuples, optional
        List of (index, section_name) tuples to add section headers.
        E.g., [(0, 'Shock Processes'), (16, 'Dynamic'), (20, 'Behavioral')]
    prior_dists : list of str, optional
        Prior distribution names for each parameter (e.g. 'Beta', 'Normal', 'Invgamma').
        If provided along with prior_args1 and prior_args2, a Prior column is added.
    prior_args1 : list of float, optional
        First prior hyperparameter (mean / shape) for each parameter.
    prior_args2 : list of float, optional
        Second prior hyperparameter (std / scale) for each parameter.
        
    Returns
    -------
    latex_str : str
        The LaTeX table as a string
    """
    
    def format_param_name(name):
        """Convert parameter name to LaTeX math format."""
        # Greek letters mapping
        greek_letters = {
            'rho': r'\rho', 'sigma': r'\sigma', 'theta': r'\theta',
            'psi': r'\psi', 'gamma': r'\gamma', 'zeta': r'\zeta',
            'alpha': r'\alpha', 'beta': r'\beta', 'delta': r'\delta',
            'epsilon': r'\epsilon', 'eta': r'\eta', 'kappa': r'\kappa',
            'lambda': r'\lambda', 'mu': r'\mu', 'nu': r'\nu',
            'phi': r'\phi', 'chi': r'\chi', 'omega': r'\omega'
        }
        
        # Replace Greek letters with LaTeX commands
        latex_name = name
        for greek, latex_greek in greek_letters.items():
            # Handle cases like 'rhom' -> '\rho_m'
            if latex_name.startswith(greek):
                rest = latex_name[len(greek):]
                if rest and rest[0] not in ['_', ' ', '']:
                    # Single letter after greek name without underscore
                    latex_name = latex_greek + '_{' + rest + '}'
                elif rest.startswith('_'):
                    # Already has underscore, use braces for subscript
                    parts = rest[1:].split('_')
                    if len(parts) == 1:
                        latex_name = latex_greek + '_{' + parts[0] + '}'
                    else:
                        # Multiple underscores, keep first subscript
                        latex_name = latex_greek + '_{' + parts[0] + '}' + '_{' + '_'.join(parts[1:]) + '}'
                else:
                    latex_name = latex_greek + rest
                break
        
        # Wrap in math mode
        return f'${latex_name}$'
    
    n_params = len(results['mean'])
    
    if param_names is None:
        param_names = [f'theta_{i}' for i in range(n_params)]
    
    # Format parameter names for LaTeX
    latex_param_names = [format_param_name(name) for name in param_names]
    
    # Determine how many models we have
    n_models = 1
    if mode_alt1 is not None:
        n_models = 2
    if mode_alt2 is not None:
        n_models = 3
    
    # Set default column names
    if col_names is None:
        col_names = ['Baseline', 'Model 2', 'Model 3'][:n_models]
    
    # Check if prior info is provided
    has_prior = (prior_dists is not None and prior_args1 is not None and prior_args2 is not None)
    
    # Build column spec with separators: l|ccccc|c for baseline + 1 alt
    prior_col = 'c|' if has_prior else ''
    if n_models == 1:
        col_spec = f'l|{prior_col}ccccc'
    elif n_models == 2:
        col_spec = f'l|{prior_col}ccccc|c'
    else:  # n_models == 3
        col_spec = f'l|{prior_col}ccccc|c|c'
    
    # Start building the LaTeX table
    latex_lines = []
    latex_lines.append('\\begin{table}[htbp]')
    latex_lines.append('\\centering')
    latex_lines.append('\\footnotesize')
    if caption:
        latex_lines.append(f'\\caption{{{caption}}}')
    if label:
        latex_lines.append(f'\\label{{{label}}}')
    latex_lines.append(f'\\begin{{tabular}}{{{col_spec}}}')
    
    # Create header
    header_row = ['Parameter']
    if has_prior:
        header_row.append('Prior')
    header_row.append('\\multicolumn{5}{c}{' + col_names[0] + '}')
    for i in range(1, n_models):
        header_row.append(col_names[i])
    latex_lines.append(' & '.join(header_row) + ' \\\\')
    latex_lines.append('\\hline')
    
    # Create subheader with column names
    subheader = [' ']
    if has_prior:
        subheader.append(' ')
    subheader.extend(['Mode', 'Mean', 'Std', '5\\%', '95\\%'])
    for _ in range(n_models - 1):
        subheader.append('Mode')
    latex_lines.append(' & '.join(subheader) + ' \\\\')
    latex_lines.append('\\hline')
    
    # Create a set of section indices for quick lookup
    section_dict = {}
    if section_separators:
        for idx, name in section_separators:
            section_dict[idx] = name
    
    # Map prior distribution names to LaTeX-friendly display
    _prior_display = {
        'beta': 'Beta', 'normal': 'Normal', 'invgamma': 'Inv-Gamma',
        'gamma': 'Gamma', 'uniform': 'Uniform',
    }
    
    # Add data rows
    for i, latex_name in enumerate(latex_param_names):
        # Check if we need to add a section header
        if i in section_dict:
            latex_lines.append(section_dict[i] + ' \\\\')
            latex_lines.append('\\hline')
        
        row = [latex_name]
        
        # Add prior column if provided
        if has_prior:
            dist_name = _prior_display.get(prior_dists[i].lower(), prior_dists[i])
            row.append(f'{dist_name}({prior_args1[i]},{prior_args2[i]})')
        
        # Add baseline model results
        row.append(f'{results["mode"][i]:.3f}')
        row.append(f'{results["mean"][i]:.3f}')
        row.append(f'{results["std"][i]:.3f}')
        row.append(f'{results["quantiles"][0, i]:.3f}')
        row.append(f'{results["quantiles"][2, i]:.3f}')
        
        # Add alternative model 1 mode if provided
        if mode_alt1 is not None:
            row.append(f'{mode_alt1[i]:.3f}')
        
        # Add alternative model 2 mode if provided
        if mode_alt2 is not None:
            row.append(f'{mode_alt2[i]:.3f}')
        
        latex_lines.append(' & '.join(row) + ' \\\\')
    
    latex_lines.append('\\hline')
    
    # Add mode log-posterior
    mlp_row = ['Mode log-posterior']
    if has_prior:
        mlp_row.append('')
    mlp_row.append(f'\\multicolumn{{5}}{{c}}{{{results["mode_log_posterior"]:.2f}}}')
    
    # Add alternative model log-posteriors as single values if provided
    # Note: Since alternates only have mode params, we can't compute log-posterior
    # so we just leave empty or user can manually add
    for _ in range(n_models - 1):
        mlp_row.append('')
    
    latex_lines.append(' & '.join(mlp_row) + ' \\\\')
    
    latex_lines.append('\\end{tabular}')
    latex_lines.append('\\end{table}')
    
    latex_str = '\n'.join(latex_lines)
    
    # Save to file if filename is provided
    if filename is not None:
        with open(filename, 'w') as f:
            f.write(latex_str)
        print(f"LaTeX table saved to {filename}")
    
    return latex_str

def plot_mcmc_chains(results, param_names=None, figsize=(20, 16), burn_in=None):
    """
    Plot MCMC chains for all parameters.
    
    Parameters:
    -----------
    results : dict
        Results dictionary from blocked_rwmh_sampler containing 'chain' key
    param_names : list, optional
        List of parameter names for labeling. If None, uses generic labels.
    figsize : tuple
        Figure size (width, height)
    burn_in : int, optional
        Number of burn-in samples to mark with vertical line
    """
    chain = results['chain']
    n_draws, n_params = chain.shape
    
    if param_names is None:
        param_names = [f'param_{i}' for i in range(n_params)]
    
    # Create subplot grid (4 columns)
    n_cols = 4
    n_rows = int(np.ceil(n_params / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()
    
    for i in range(n_params):
        ax = axes[i]
        ax.plot(chain[:, i], linewidth=0.5, alpha=0.8)
        ax.set_title(param_names[i], fontsize=10, fontweight='bold')
        ax.set_xlabel('Iteration', fontsize=8)
        ax.set_ylabel('Value', fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Mark burn-in period if specified
        if burn_in is not None:
            ax.axvline(x=burn_in, color='red', linestyle='--', 
                      linewidth=1, alpha=0.5, label='Burn-in')
            if i == 0:  # Add legend to first plot only
                ax.legend(fontsize=8)
    
    # Hide unused subplots
    for i in range(n_params, len(axes)):
        axes[i].axis('off')
    
    fig.suptitle('MCMC Parameter Chains', fontsize=14, fontweight='bold', y=0.995)
    fig.tight_layout()
    
    return fig, axes


################################################
## update G
#################################################

from aux_fns import JtoFdict, redform_jacob

import copy


def update_G(theta, DSGE_mod, unknowns, targets, exogenous, Jk, Fk, modssin, T,blockids,Etype):
      
    modssout = copy.deepcopy(modssin)
    sd_out = {}

    if Etype in [3,4]:
        modssout['psi']=1*theta[16]
        modssout['rhom']=1*theta[17]
        modssout['zeta_p']=1*theta[18] 
        modssout['zeta_w']=1*theta[19] 
      
    if Etype in [1,2]:
        modssout['psi']=1*theta[18]
        modssout['rhom']=1*theta[19]
        modssout['zeta_p']=1*theta[20] 
        modssout['zeta_w']=1*theta[21] 
        modssout['theta']=1*theta[22]
        modssout['theta_prof']=1*theta[23]

    if Etype in [1]:

        modssout['gamma0']=1*theta[24]
        modssout['gamma0_prof']=1*theta[25]

    if Etype in [5]:
        modssout['psi']=1*theta[16]
        modssout['rhom']=1*theta[17]
        modssout['zeta_p']=1*theta[18] 
        modssout['zeta_w']=1*theta[19] 
        modssout['theta']=1*theta[20]
        modssout['theta_prof']=1*theta[21]
        modssout['gamma0']=1*theta[22]
        modssout['gamma0_prof']=1*theta[23]



    modssout['delta0']=1/(1-modssout['theta'])-1
    modssout['delta0_prof']=1/(1-modssout['theta_prof'])-1

    if Etype in [1,2,4,5]: # manipulate jacobians

        # household
        price_list=['rp', 'w','hours','Tax','govT', 'd']                              # forecast block price list
        modssout['theta']=1-1/(1+modssout['delta0'])
        jac_redform = redform_jacob(Jk, Fk, price_list, modssout['gamma0'], modssout['delta0'])

        # philips curves
        Jk_pc=DSGE_mod.blocks[blockids[0]].jacobian(modssout,DSGE_mod.blocks[blockids[0]].inputs,T=T)
        Fk_pc=JtoFdict(Jk_pc)
        Jk_pc_behave=redform_jacob(Jk_pc,Fk_pc,['mc','r','eta_p'],modssout['gamma0_prof'],modssout['delta0_prof'])

        Jk_pc_behave=redform_jacob(Jk_pc_behave,Fk_pc,['MRSC','MRSH','eta_w'],modssout['gamma0'],modssout['delta0']) # use household params for wage union
        
        # firm blocks
        Jk_firm=DSGE_mod.blocks[blockids[1]].jacobian(modssout,DSGE_mod.blocks[blockids[1]].inputs,T=T)
        Fk_firm=JtoFdict(Jk_firm)
        Jk_firm_behave=redform_jacob(Jk_firm,Fk_firm,['r'],modssout['gamma0_prof'],modssout['delta0_prof'])

        Jk_fund=DSGE_mod.blocks[blockids[2]].jacobian(modssout,DSGE_mod.blocks[blockids[2]].inputs,T=T)
        Fk_fund=JtoFdict(Jk_fund)
        Jk_fund_behave=redform_jacob(Jk_fund,Fk_fund,['Div', 'Div_k', 'r','eta_rp'],modssout['gamma0_prof'],modssout['delta0_prof'])

        # forecasts
        Jk_forecast=DSGE_mod.blocks[blockids[3]].jacobian(modssout,DSGE_mod.blocks[blockids[3]].inputs,T=T)
        Fk_forecast=JtoFdict(Jk_forecast)
        Jk_forecast_behave=redform_jacob(Jk_forecast,Fk_forecast,['pi','Y'],modssout['gamma0'],modssout['delta0'])
        Jk_forecast_behave_prof=redform_jacob(Jk_forecast,Fk_forecast,['pi','Y'],modssout['gamma0_prof'],modssout['delta0_prof']) # different coefs for profs and households

        Jk_forecast_behave['CPISPF_res']['pi']=1*Jk_forecast_behave_prof['CPISPF_res']['pi']
        Jk_forecast_behave['CPISPF']['pi']=1*Jk_forecast_behave_prof['CPISPF']['pi']

        Jk_forecast_behave['GDPSPF_res']['Y']=1*Jk_forecast_behave_prof['GDPSPF_res']['Y']
        Jk_forecast_behave['GDPSPF']['Y']=1*Jk_forecast_behave_prof['GDPSPF']['Y']

        # solved model

        Gsolvent = DSGE_mod.solve_jacobian(modssout, unknowns, targets, exogenous, T=T,\
        Js={'hh2a_simple_new': jac_redform, 'pcs': Jk_pc_behave, 'fund': Jk_fund_behave, 'firm_to_capital_firm_combined_solved': Jk_firm_behave, 'forecast_block': Jk_forecast_behave})
      
    else: # RE Jacobian
        
        Gsolvent = DSGE_mod.solve_jacobian(modssout, unknowns, targets, exogenous, T=T,Js={'hh2a_simple_new': Jk})

    return Gsolvent


################################################
## log likelihood and log priors
#################################################

import sequence_jacobian as sj
from scipy.stats import chi2

def log_priors(theta, dists, As, Bs):

    #   Inputs:
    # -     Parameter Draw Theta
    # -     List of Known Distributions ['Name',...] where Name is one of 'Normal', 'Uniform', 'Invgamma', 'Gamma', 'Beta'
    # -     HYPER-PARAMETERS for each dist:
    # -         List of Arguments A_s (First argument in Known Distribution, Dist-specific)
    # -         List of Arguments B_s (Second argument in Known Distribution, Dist-specific)

    LP = 0                                                  # Initialise Log Prior

    for k in range(len(theta)):
        LP = LP + log_prior(theta[k], dists[k], As[k], Bs[k])

    return LP

def log_prior(theta_j, dist, arg1, arg2):
    """Calculate log prior probability of 'theta', if prior is from family
    'dist' with parameters 'arg1' and 'arg2' (depends on prior)"""
    if dist == 'Normal':
        mu = arg1
        sigma = arg2
        return - 0.5 * ((theta_j - mu)/sigma)**2
    elif dist == 'Uniform':
        lb = arg1
        ub = arg2
        return - np.log(ub-lb)
    elif dist == 'Invgamma_hs':                                                 # I think this horseshoe invgamma was previously used instead of invgamma
        s = arg1
        v = arg2
        return (-v-1) * np.log(theta_j) - v*s**2/(2*theta_j**2)
    elif dist == 'Invgamma':                                                     # note it takes mean and standard deviation as arguments
        alpha = (arg1 / arg2)**2  + 2
        beta = arg1 * (alpha - 1)
        #return -((beta+1)/2)*np.log(theta_j**2) - beta*(alpha**2)/(2*(theta_j**2))
        return (-alpha - 1) * np.log(theta_j) - beta / theta_j
    elif dist == 'Gamma':
        scale = arg2**2 / arg1  # Don't overwrite theta_j!
        k = arg1 / scale
        return (k-1) * np.log(theta_j) - theta_j/scale  # Use original theta_j
    elif dist == 'Beta':                                                        # note it takes mean and standard deviation as arguments 
        alpha = (arg1*(1 - arg1) - arg2**2) / (arg2**2 / arg1)
        beta = alpha / arg1 - alpha
        if theta_j>=0 and theta_j<=1:
            return (alpha-1)*np.log(theta_j) + (beta-1)*np.log(1-theta_j)
        else:
            return -100000000000000000000000
        #return (alpha-1) * np.log(theta_j) + (beta-1) * np.log(1-theta_j)
    else:
        raise ValueError('Distribution provided is not implemented in log_prior!')



def LL_DSGE(theta, data, outputs_obs, dists, args1, args2, T,Gsolvent,modssin,glist=['i','pi','CPIMICH','CPISPF'],update_rhos=True):

    # Unpacking the data for constructing LL(Y|theta)

    data = data

    # 1.UNPACK PARAMETER DRAW & CALIBRATE


    # shock parameters 

    rho_C = 1*theta[0]
    rho_r = 1*theta[1]
    rho_g = 1*theta[2]
    rho_z = 1*theta[3]
    rho_rp = 1*theta[4]
    rho_p = 1*theta[5]
    rho_w = 1*theta[6]

    theta_p = 1*theta[14]
    theta_w = 1*theta[15]


    sigma_C = 1*theta[7]
    sigma_r = 1*theta[8]
    sigma_g = 1*theta[9]
    sigma_z = 1*theta[10]
    sigma_rp = 1*theta[11]
    sigma_p = 1*theta[12]
    sigma_w = 1*theta[13]


    if len(outputs_obs)>7:

        sigma_Mich = 1*theta[16] #0.1245 # calibrate based on data e.g.boostrap survey mean see (../Empirical/MP_IRFS/MP_IRFs_vR.ipynb)
        sigma_SPF = 1*theta[17] #0.101

    # Construct exogenous_shocks

    if update_rhos:

        eta_C =  (rho_C**np.arange(T))*sigma_C
        eta_rp = (rho_rp**np.arange(T))*sigma_rp
        eta_z =  (rho_z**np.arange(T))*sigma_z
        eta_r =  (rho_r**np.arange(T))*sigma_r
        eta_g =  (rho_g**np.arange(T))*sigma_g
        # ARMA processes to MA representation with origin at pulse eps[0]=1*sd, eps[-1]=0
        # Note minus sign in front of MA part consistent with Smets-Wouters form.
        # y(t) = py(t-1) + e_t - q e(t-1) = py(t-1) + e_t + q' e(t-1)  where q'=-q

        eta_p=np.zeros(T)
        eta_p[0]=sigma_p
        eta_p[1]=rho_p*eta_p[0]-theta_p*eta_p[0]
        eta_p[2:T]=eta_p[1]*(rho_p**np.arange(1,T-1)) 

        eta_w=np.zeros(T)
        eta_w[0]=sigma_w
        eta_w[1]=rho_w*eta_w[0]-theta_w*eta_w[0]
        eta_w[2:T]=eta_w[1]*(rho_w**np.arange(1,T-1))

    else:
        eta_C=np.zeros(T)
        eta_C[0]=sigma_C
        eta_rp=np.zeros(T)
        eta_rp[0]=sigma_rp
        eta_z=np.zeros(T)
        eta_z[0]=sigma_z
        eta_r=np.zeros(T)
        eta_r[0]=sigma_r
        eta_g=np.zeros(T)
        eta_g[0]=sigma_g
        eta_p=np.zeros(T)
        eta_p[0]=sigma_p
        eta_w=np.zeros(T)
        eta_w[0]=sigma_w

    if len(outputs_obs)>7:  
    # measurement shocks      
        eta_mich=np.zeros(T)
        eta_mich[0]=sigma_Mich
        eta_spf=np.zeros(T)
        eta_spf[0]=sigma_SPF

    # 2. SIMULATION OF GE IMPULSE RESPONSE FUNCTIONS to PULSES at ORIGIN (for Simulation-Based Covariance Extraction)                                                                    

    M=np.empty((T, len(outputs_obs),len(outputs_obs)))                              # covariance in the obs is T x N_observables x N_shocks

    for i, o in enumerate(outputs_obs):
        if o in glist:
                M[:,i,0]=Gsolvent[o]['eps_C']@eta_C
                M[:,i,1]=Gsolvent[o]['eps_rp']@eta_rp
                M[:,i,2]=Gsolvent[o]['eps_z']@eta_z
                M[:,i,3]=Gsolvent[o]['eps_r']@eta_r
                M[:,i,4]=Gsolvent[o]['eps_g']@eta_g
                M[:,i,5]=Gsolvent[o]['eps_p']@eta_p
                M[:,i,6]=Gsolvent[o]['eps_w']@eta_w

                if len(outputs_obs)>7:
                    M[:,i,7]=Gsolvent[o]['epsMich']@eta_mich
                    M[:,i,8]=Gsolvent[o]['epsSPF']@eta_spf  
        else:

                M[:,i,0]=Gsolvent[o]['eps_C']@eta_C/modssin[o]
                M[:,i,1]=Gsolvent[o]['eps_rp']@eta_rp/modssin[o]
                M[:,i,2]=Gsolvent[o]['eps_z']@eta_z/modssin[o]
                M[:,i,3]=Gsolvent[o]['eps_r']@eta_r/modssin[o]
                M[:,i,4]=Gsolvent[o]['eps_g']@eta_g/modssin[o]
                M[:,i,5]=Gsolvent[o]['eps_p']@eta_p/modssin[o]
                M[:,i,6]=Gsolvent[o]['eps_w']@eta_w/modssin[o]
                
                if len(outputs_obs)>7:
                    M[:,i,7]=Gsolvent[o]['epsMich']@eta_mich/modssin[o]
                    M[:,i,8]=Gsolvent[o]['epsSPF']@eta_spf/modssin[o]  


    Sigma_YY = sj.estimation.all_covariances(M, np.ones(len(outputs_obs)))

    # step 3: compute the log-likelihood 
    try:
        loglik = sj.estimation.log_likelihood(data, Sigma_YY)
    except np.linalg.LinAlgError:
        # Return large penalty if covariance matrix is not positive definite
        return 1e10

    LLF=loglik+log_priors(theta, dists, args1, args2)                       
    
    
    LLF = -1*LLF

    return LLF



"""
Blocked Random Walk Metropolis-Hastings Sampler
Optimized to minimize expensive Jacobian (G) recalculations.

Parameters 0-15 ("cheap") can be updated without recalculating G.
Parameters 15-22 ("expensive") requireaG recalculation when changed.
"""


def blocked_rwmh_sampler(
    theta0,
    n_draws,
    proposal_cov,
    # Model-specific arguments (you'll need to pass these)
    data_obs,
    output_obs,
    glist,
    priordists,
    args1,
    args2,
    T,
    ss0_redform,
    hank_model,
    unknowns_dyn,
    targets_dyn,
    exogenous_dyn,
    Jk,
    Fk,
    blockids,
    # Sampler configuration
    expensive_params=None,  # Default: indices 15-22
    cheap_updates_per_expensive=10,  # Ratio of cheap to expensive updates
    burn_in=0.5,
    adapt_cov=True,
    adapt_interval=50,
    target_acceptance=0.234,
    verbose=True,
    seed=None,
    # For continuing chains
    prev_chain=None,
    prev_log_post_chain=None,
    scale=None,
    prev_G=None,
    Etype=1
):
    """
    Blocked Random Walk Metropolis-Hastings sampler that minimizes 
    expensive G Jacobian recalculations.
    
    The sampler alternates between:
    1. CHEAP BLOCK: Update parameters 0-14, reusing current G
    2. EXPENSIVE BLOCK: Update parameters 15-22, recalculating G
    
    Parameters
    ----------
    theta0 : array-like
        Initial parameter vector (n_params,)
    n_draws : int
        Total number of MCMC draws (including burn-in)
    proposal_cov : array-like
        Initial proposal covariance matrix (n_params, n_params)
    expensive_params : list or range, optional
        Indices of parameters requiring G recalculation. Default: range(15, 23)
    cheap_updates_per_expensive : int
        Number of cheap parameter updates per expensive update. Default: 10
        Higher values = fewer G recalculations but potentially slower mixing
    burn_in : float
        Fraction of draws to discard as burn-in (default 0.5)
    adapt_cov : bool
        Whether to adapt the proposal covariance during burn-in
    adapt_interval : int
        Number of draws between covariance adaptations
    target_acceptance : float
        Target acceptance rate (0.234 is optimal for high dimensions)
    verbose : bool
        Whether to print progress updates
    seed : int, optional
        Random seed for reproducibility
    prev_chain, prev_log_post_chain, scale, prev_G : optional
        For continuing from a previous chain
        
    Returns
    -------
    results : dict
        Dictionary containing chain, statistics, and diagnostics
    """
    
    if seed is not None:
        np.random.seed(seed)
    
    n_params = len(theta0)
    
    # Define parameter blocks
    if expensive_params is None:
        expensive_params = list(range(16, 24))
    else:
        expensive_params = list(expensive_params)
    
    cheap_params = [i for i in range(n_params) if i not in expensive_params]
    
    n_cheap = len(cheap_params)
    n_expensive = len(expensive_params)
    

    # Initialize or continue chain
    if prev_chain is not None:
        chain = np.vstack((prev_chain['chain'], np.zeros((n_draws, n_params))))
        log_post_chain = np.hstack((prev_chain['log_posterior'], np.zeros(n_draws)))
        start_idx = prev_chain['chain'].shape[0]
        n_burn = 0  # No burn-in when continuing
        theta_current = np.array(prev_chain['chain'][-1], dtype=float)
        if prev_G is not None:
            G_current = prev_G
        else:
            G_current = update_G(
                theta_current, hank_model, unknowns_dyn, targets_dyn,
                exogenous_dyn, Jk, Fk, ss0_redform, T, blockids,Etype
            )
      
        scale_cheap = prev_chain['scale_cheap']
        scale_expensive = prev_chain['scale_expensive']
        proposal_cov=np.vstack([np.hstack([prev_chain['proposal_cov_cheap'], np.zeros((n_cheap,n_expensive))]),np.hstack([np.zeros((n_expensive,n_cheap)), prev_chain['proposal_cov_expensive']])])
    
    else:
        start_idx = 0
        n_burn = int(burn_in * n_draws)
        chain = np.zeros((n_draws, n_params))
        log_post_chain = np.zeros(n_draws)
        theta_current = np.array(theta0, dtype=float)
        scale = 2.38**2 / n_params
        G_current = update_G(
            theta_current, hank_model, unknowns_dyn, targets_dyn,
            exogenous_dyn, Jk, Fk, ss0_redform, T, blockids,Etype
        )
    
        # Separate scales for each block
        scale_cheap = scale
        scale_expensive = scale


    # Extract block covariances
    proposal_cov = np.array(proposal_cov, dtype=float)
    cov_cheap = proposal_cov[np.ix_(cheap_params, cheap_params)]
    cov_expensive = proposal_cov[np.ix_(expensive_params, expensive_params)]
    
    # Ensure positive definiteness
    cov_cheap = cov_cheap + 1e-8 * np.eye(n_cheap)
    cov_expensive = cov_expensive + 1e-8 * np.eye(n_expensive)
    

    # Evaluate initial log posterior
    try:
        log_post_current = -LL_DSGE(
            theta_current, data_obs, output_obs, priordists,
            args1, args2, T, G_current, ss0_redform,glist
        )
        if verbose:
            print(f'Initial log posterior: {log_post_current}')
    except Exception as e:
        raise ValueError(f"Error evaluating log posterior at initial point: {e}")
    
    if not np.isfinite(log_post_current):
        raise ValueError("Initial parameter vector has non-finite log posterior.")
    
    # Tracking
    n_accepted_cheap = 0
    n_accepted_expensive = 0
    n_proposed_cheap = 0
    n_proposed_expensive = 0
    n_G_updates = 0
    
    if verbose:
        print("=" * 70)
        print("Blocked Random Walk Metropolis-Hastings Sampler")
        print("=" * 70)
        print(f"Number of parameters: {n_params}")
        print(f"  Cheap parameters (no G update): {cheap_params}")
        print(f"  Expensive parameters (G update): {expensive_params}")
        print(f"Total draws: {n_draws}")
        print(f"Burn-in: {n_burn} ({burn_in*100:.0f}%)")
        print(f"Cheap updates per expensive: {cheap_updates_per_expensive}")
        print(f"Expected G updates: ~{n_draws // (cheap_updates_per_expensive + 1)}")
        print("=" * 70)
    
    draw_idx = 0
    iteration = 0
    
    while draw_idx < n_draws:
        iteration += 1
        
         # ============================================================
        # ADAPTATION (during burn-in only)
        # ============================================================
        #if adapt_cov and draw_idx > 0 and draw_idx < n_burn and draw_idx % adapt_interval == 0:

        if adapt_cov and iteration > 0 and iteration % adapt_interval == 0:

            # Compute acceptance rates
            rate_cheap = n_accepted_cheap / max(1, n_proposed_cheap)
            rate_expensive = n_accepted_expensive / max(1, n_proposed_expensive)
            # Adapt scales separately for each block
            if rate_cheap < target_acceptance - 0.05:
                scale_cheap *= 0.9
            elif rate_cheap > target_acceptance + 0.05:
                scale_cheap *= 1.1
            
            if rate_expensive < target_acceptance - 0.05:
                scale_expensive *= 0.9
            elif rate_expensive > target_acceptance + 0.05:
                scale_expensive *= 1.1
            
            # Update block covariances from chain history
            if draw_idx > 2 * n_params:
                chain_so_far = chain[:(start_idx + draw_idx)]
                
                # Update cheap block covariance
                cheap_samples = chain_so_far[:, cheap_params]
                cov_cheap = np.cov(cheap_samples.T) + 1e-8 * np.eye(n_cheap)
                
                # Update expensive block covariance
                expensive_samples = chain_so_far[:, expensive_params]
                cov_expensive = np.cov(expensive_samples.T) + 1e-8 * np.eye(n_expensive)
            
            if verbose and draw_idx % (5 * adapt_interval) == 0:
                print(f"  Draw {draw_idx:6d}/{n_draws}: "
                      f"cheap_acc={rate_cheap:.3f} (scale={scale_cheap:.4f}), "
                      f"expensive_acc={rate_expensive:.3f} (scale={scale_expensive:.4f}), "
                      f"G_updates={n_G_updates}")   

        # ============================================================
        # CHEAP BLOCK: Update parameters 0-14, reuse G
        # ============================================================
        for cheap_iter in range(cheap_updates_per_expensive):
            if draw_idx >= n_draws:
                break
            
            theta_proposed = theta_current.copy()
            
            # Propose only cheap parameters
            try:
                cheap_step = np.random.multivariate_normal(
                    np.zeros(n_cheap), scale_cheap * cov_cheap
                )
            except np.linalg.LinAlgError:
                cov_cheap_reg = cov_cheap + 1e-6 * np.eye(n_cheap)
                cheap_step = np.random.multivariate_normal(
                    np.zeros(n_cheap), scale_cheap * cov_cheap_reg
                )
            
            theta_proposed[cheap_params] += cheap_step
            
            # Evaluate WITHOUT recalculating G
            try:
                log_post_proposed = -LL_DSGE(
                    theta_proposed, data_obs, output_obs, priordists,
                    args1, args2, T, G_current, ss0_redform,glist
                )
            except Exception:
                log_post_proposed = -np.inf
            
            # MH accept/reject
            n_proposed_cheap += 1
            if np.isfinite(log_post_proposed):
                log_alpha = log_post_proposed - log_post_current
                alpha = min(1.0, np.exp(log_alpha))
            else:
                alpha = 0.0
            
            if np.random.uniform() < alpha:
                theta_current = theta_proposed.copy()
                log_post_current = log_post_proposed
                n_accepted_cheap += 1
            
            # Store
            chain[start_idx + draw_idx] = theta_current
            log_post_chain[start_idx + draw_idx] = log_post_current
            draw_idx += 1



        # ============================================================
        # EXPENSIVE BLOCK: Update parameters 16-23, recalculate G
        # ============================================================
        if draw_idx >= n_draws:
            break
        
        theta_proposed = theta_current.copy()
        
        # Propose only expensive parameters
        try:
            expensive_step = np.random.multivariate_normal(
                np.zeros(n_expensive), scale_expensive * cov_expensive
            )
        except np.linalg.LinAlgError:
            cov_expensive_reg = cov_expensive + 1e-6 * np.eye(n_expensive)
            expensive_step = np.random.multivariate_normal(
                np.zeros(n_expensive), scale_expensive * cov_expensive_reg
            )
        
        theta_proposed[expensive_params] += expensive_step
        
        # Must recalculate G for expensive parameters
        try:
            G_proposed = update_G(
                theta_proposed, hank_model, unknowns_dyn, targets_dyn,
                exogenous_dyn, Jk, Fk, ss0_redform, T, blockids,Etype
            )
            n_G_updates += 1
            
            log_post_proposed = -LL_DSGE(
                theta_proposed, data_obs, output_obs, priordists,
                args1, args2, T, G_proposed, ss0_redform,glist
            )
        except Exception:
            log_post_proposed = -np.inf
            G_proposed = None
        
        # MH accept/reject
        n_proposed_expensive += 1
        if np.isfinite(log_post_proposed):
            log_alpha = log_post_proposed - log_post_current
            alpha = min(1.0, np.exp(log_alpha))
        else:
            alpha = 0.0
        
        if np.random.uniform() < alpha:
            theta_current = theta_proposed.copy()
            log_post_current = log_post_proposed
            G_current = copy.deepcopy(G_proposed)
            n_accepted_expensive += 1
        
        # Store
        chain[start_idx + draw_idx] = theta_current
        log_post_chain[start_idx + draw_idx] = log_post_current
        draw_idx += 1
        

    
    # ============================================================
    # COMPUTE RESULTS
    # ============================================================
    
    total_draws = start_idx + n_draws
    acceptance_rate_cheap = n_accepted_cheap / max(1, n_proposed_cheap)
    acceptance_rate_expensive = n_accepted_expensive / max(1, n_proposed_expensive)
    overall_acceptance = (n_accepted_cheap + n_accepted_expensive) / (n_proposed_cheap + n_proposed_expensive)
    
    # Post burn-in chain
    posterior_chain = chain[n_burn:]
    posterior_log_post = log_post_chain[n_burn:]
    
    # Compute statistics
    mode_idx = np.argmax(posterior_log_post)
    mode = posterior_chain[mode_idx]
    
    mean = np.mean(posterior_chain, axis=0)
    std = np.std(posterior_chain, axis=0)
    cov = np.cov(posterior_chain.T)
    
    quantiles = np.percentile(posterior_chain, [5, 50, 95], axis=0)
    
    if verbose:
        print("=" * 70)
        print("MCMC Complete")
        print("=" * 70)
        print(f"Total draws stored: {len(chain)}")
        print(f"Post burn-in draws: {len(posterior_chain)}")
        print(f"Acceptance rates:")
        print(f"  Cheap block (params {cheap_params[0]}-{cheap_params[-1]}): {acceptance_rate_cheap:.3f}")
        print(f"  Expensive block (params {expensive_params[0]}-{expensive_params[-1]}): {acceptance_rate_expensive:.3f}")
        print(f"  Overall: {overall_acceptance:.3f}")
        print(f"G Jacobian updates: {n_G_updates}")
        print(f"G updates saved: ~{n_draws - n_G_updates} "
              f"({100*(1 - n_G_updates/n_draws):.1f}% reduction)")
        print("=" * 70)
    
    return {
        'chain': chain,
        'posterior_chain': posterior_chain,
        'log_posterior': log_post_chain,
        'acceptance_rate': overall_acceptance,
        'acceptance_rate_cheap': acceptance_rate_cheap,
        'acceptance_rate_expensive': acceptance_rate_expensive,
        'mode': mode,
        'mode_log_posterior': posterior_log_post[mode_idx],
        'mean': mean,
        'std': std,
        'cov': cov,
        'quantiles': quantiles,
        'scale_cheap': scale_cheap,
        'scale_expensive': scale_expensive,
        'proposal_cov_cheap': cov_cheap,
        'proposal_cov_expensive': cov_expensive,
        'n_G_updates': n_G_updates,
        'G_current': G_current,  # For continuing the chain
    }




def compute_hessian(x0, data_obs, output_obs, priordists, args1, args2, T, ss0_redform, glist,
                    hank_model, unknowns_dyn, targets_dyn, exogenous_dyn, Jk, Fk, blockids, Etype=1,
                    step_size=1e-4, dyn_idx=None, adaptive_h=True):
    """
    Compute the Hessian matrix of -LL_DSGE (negative log-likelihood) with respect to parameters.

    Uses:
      - Parameter-scaled step sizes (adaptive_h=True): h_i = step_size * max(|x_i|, 0.01)
        so that params of very different magnitudes (e.g. psi~12 vs gamma~1e-4) all get
        sensible perturbation sizes.
      - Central differences for diagonal entries: (f(x+h) - 2f(x) + f(x-h)) / h^2
        This is O(h^2) accurate versus the O(h) forward-difference formula, removing
        the systematic bias that most commonly causes non-PSD Hessians.
      - Forward differences for off-diagonal cross terms (unchanged): avoids the 4x
        blowup in G evaluations that full central cross-partials would require.
      - Explicit symmetrisation before return.

    Parameters:
    -----------
    x0 : array-like
        Parameter values at which to compute the Hessian
    data_obs, output_obs, priordists, args1, args2, T, ss0_redform, glist :
        Arguments passed to LL_DSGE
    hank_model, unknowns_dyn, targets_dyn, exogenous_dyn, Jk, Fk, blockids :
        Arguments needed for update_G
    step_size : float, optional
        Base step size for numerical derivatives (default 1e-4). With adaptive_h=True
        this is the relative step; without it is the absolute step.
    dyn_idx : int or None, optional
        Index of the first parameter that requires recomputing G (Jacobian).
        Parameters below this index are "cheap" (no G update needed).
        If None, auto-determined from Etype:
          Etype 1,2 -> 18 (16 shock params + 2 measurement noise)
          Etype 3,4,5 -> 16 (16 shock params only)
    adaptive_h : bool, optional
        If True (default), scale h_i = step_size * max(|x_i|, 0.01) per parameter.
        If False, use a uniform h = step_size for all parameters.

    Returns:
    --------
    hessian : ndarray
        Hessian matrix of shape (n_params, n_params), symmetrised.
    """
    # Auto-determine dyn_idx from Etype if not specified
    if dyn_idx is None:
        if Etype in [1, 2]:
            dyn_idx = 18  # 16 shock params + 2 measurement noise (sigma_Mich, sigma_SPF)
        else:  # Etype in [3, 4, 5]
            dyn_idx = 16  # 16 shock params only

    n_params = len(x0)
    hessian = np.zeros((n_params, n_params))

    # Per-parameter step sizes
    if adaptive_h:
        h = step_size * np.maximum(np.abs(x0), 0.01)
    else:
        h = np.full(n_params, step_size)

    # Compute G and f at x0
    G_current = update_G(x0, hank_model, unknowns_dyn, targets_dyn, exogenous_dyn, Jk, Fk, ss0_redform, T, blockids, Etype)
    f0 = -LL_DSGE(x0, data_obs, output_obs, priordists, args1, args2, T, G_current, ss0_redform, glist, update_rhos=True)
    print("Computed f0 and G at x0")
    print(f"f0: {f0:.4f}")
    # Precompute G for +h and -h single perturbations of expensive params (dyn_idx onwards).
    # G_plus[i]  : G evaluated at x + h[i]*e_i
    # G_minus[i] : G evaluated at x - h[i]*e_i  (needed for central diagonal)
    G_plus  = {}
    G_minus = {}
    for i in range(dyn_idx, n_params):
        x_pi = x0.copy(); x_pi[i] += h[i]
        x_mi = x0.copy(); x_mi[i] -= h[i]
        G_plus[i]  = update_G(x_pi, hank_model, unknowns_dyn, targets_dyn, exogenous_dyn, Jk, Fk, ss0_redform, T, blockids, Etype)
        G_minus[i] = update_G(x_mi, hank_model, unknowns_dyn, targets_dyn, exogenous_dyn, Jk, Fk, ss0_redform, T, blockids, Etype)

    # Precompute f at x ± h[i]*e_i for every parameter
    f_plus  = {}
    f_minus = {}
    for i in range(n_params):
        x_pi = x0.copy(); x_pi[i] += h[i]
        x_mi = x0.copy(); x_mi[i] -= h[i]
        G_pi = G_plus[i]  if i >= dyn_idx else G_current
        G_mi = G_minus[i] if i >= dyn_idx else G_current
        f_plus[i]  = -LL_DSGE(x_pi, data_obs, output_obs, priordists, args1, args2, T, G_pi, ss0_redform, glist, update_rhos=True)
        f_minus[i] = -LL_DSGE(x_mi, data_obs, output_obs, priordists, args1, args2, T, G_mi, ss0_redform, glist, update_rhos=True)

    # Compute Hessian
    for i in range(n_params):

        # Diagonal: central difference  (f(x+h) - 2f(x) + f(x-h)) / h^2
        # O(h^2) accurate; fixes the systematic bias from the old forward formula.
        hessian[i, i] = (f_plus[i] - 2.0 * f0 + f_minus[i]) / h[i] ** 2

        for j in range(i + 1, n_params):
            x_ij = x0.copy()
            x_ij[i] += h[i]
            x_ij[j] += h[j]

            # Determine which G to use for the joint +h_i +h_j perturbation
            if i < dyn_idx and j < dyn_idx:
                G_ij = G_current
            elif i >= dyn_idx and j < dyn_idx:
                G_ij = G_plus[i]
            elif i < dyn_idx and j >= dyn_idx:
                G_ij = G_plus[j]
            else:  # both expensive (i != j since j > i here)
                G_ij = update_G(x_ij, hank_model, unknowns_dyn, targets_dyn, exogenous_dyn, Jk, Fk, ss0_redform, T, blockids, Etype)

            f_ij = -LL_DSGE(x_ij, data_obs, output_obs, priordists, args1, args2, T, G_ij, ss0_redform, glist, update_rhos=True)

            # Forward difference cross term: (f(x+hi+hj) - f(x+hi) - f(x+hj) + f(x)) / (hi*hj)
            hessian[i, j] = (f_ij - f_plus[i] - f_plus[j] + f0) / (h[i] * h[j])
            hessian[j, i] = hessian[i, j]

        print(f"Computing Hessian: row {i+1} / {n_params}")

    # Explicit symmetrisation to remove any floating-point asymmetry
    hessian = 0.5 * (hessian + hessian.T)

    return hessian


def hessian_to_se(hessian, floor_eig=None, eig_floor=1e-6):
    """
    Convert a Hessian of the log-posterior to posterior standard errors.

    Inverts via eigendecomposition, flooring small/negative eigenvalues of the
    implied covariance (-H^{-1}) before reconstruction.

    If floor_eig is None (default), the floor is chosen automatically by
    finding the largest gap in the log-eigenvalue spectrum of the covariance
    and placing the floor at the geometric mean of the two eigenvalues that
    straddle that gap.  This separates numerical-noise directions from
    genuinely identified ones without manual tuning.  If no gap larger than
    min_gap_decades orders of magnitude is found, the fallback
    rel_floor * max_eigenvalue is used instead.

    Parameters
    ----------
    hessian : ndarray (n, n)
        Hessian of the log-posterior at the mode (negative semi-definite).
    floor_eig : float or None, optional
        Explicit eigenvalue floor.  If None (default), auto-detected from
        the eigenvalue spectrum.
 
    Returns
    -------
    se : ndarray (n,)
        Posterior standard errors.
    cov : ndarray (n, n)
        Full posterior covariance matrix.
    eigvals : ndarray (n,)
        Raw (unflored) eigenvalues of -H^{-1} — useful for diagnosing
        identification and inspecting the gap.
    """
    eigvals, eigvecs = np.linalg.eigh(-np.linalg.inv(hessian))

    if np.sum(eigvals <= 0) > 0:
        print('Warning: Hessian is not negative definite. Eigenvalues of -H^{-1} may be non-positive.')
        print(np.sum(eigvals <= 0), "non-positive eigenvalues found.")

    eigvals_floored = np.maximum(eigvals, eig_floor)
    cov = eigvecs @ np.diag(eigvals_floored) @ eigvecs.T
    se  = np.sqrt(np.diag(cov))
    return se, cov, eigvals
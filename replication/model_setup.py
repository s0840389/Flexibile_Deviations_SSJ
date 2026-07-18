"""Build the two-asset HANK model and solve it at the estimated parameters.

This module reproduces the setup cells of ``main_irf_properties.ipynb``:

  * load the observable data (``load_data``);
  * assemble the model blocks and household Jacobians (``build_model``);
  * load the four estimated parameter vectors from the mode-search pickles and
    solve the general-equilibrium Jacobian ``G`` for each expectations regime
    (``solve_models``).

The heavy lifting (steady state, block definitions, the behavioural-expectations
GE solver ``update_G``) lives unchanged in the copied ``model/`` source; here we
only orchestrate it and expose the solved objects the figure scripts need.

Expectations regimes (``Etype`` follows the original code):
    Etype=3  RE                 – rational expectations
    Etype=4  BE (fixed)         – behavioural, calibrated theta/gamma
    Etype=1  BE (est)           – behavioural, estimated, with survey data
    Etype=5  BE (est, ex E)     – behavioural, estimated, without survey data
"""
import copy
import pickle as pkl
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config

# The copied model source is on sys.path via config; import the model API.
import sequence_jacobian as sj                                    # noqa: F401
from sequence_jacobian import combine, create_model

from aux_fns import _jacobianplusF2, jacobianplusF2
from sequence_jacobian.blocks.block import Block
from sequence_jacobian.blocks.het_block import HetBlock

# Extend the SSJ block classes with the "Jacobian + fake-news matrix" method the
# behavioural solver relies on (as in the notebook setup cell).
Block.jacobianplusF2 = jacobianplusF2
HetBlock._jacobianplusF2 = _jacobianplusF2

from MJMH_steadystate import df_shocker
from Inattentive_HH_MJMH import (
    make_grid2a_simple, make_intercepts, labor_supply_2a,
    assetDemand, hatmaker, hh2a_simple_new,
)
from MJMH_dynamics import dynamic_blocks
from aux_mcmc_fns import update_G


# ---------------------------------------------------------------------------
# Model wiring constants
# ---------------------------------------------------------------------------
EXOGENOUS = ['eps_C', 'eps_rp', 'eps_z', 'eps_r', 'eps_g', 'eps_p', 'eps_w',
             'epsMich', 'epsSPF']
UNKNOWNS = ['r', 'rill', 'w', 'Y', 'Tax']
TARGETS = ['r_res', 'fund_mkt_2a', 'res_w', 'goods_mkt_2a', 'Tax_res']
HHPRICELIST = ['rp', 'w', 'hours', 'Tax', 'govT', 'discount_shock', 'd']

# Model-output variable names whose IRFs are read directly (not divided by their
# steady-state level) when forming the MA representation of the observables.
GLIST = ['dy', 'dc', 'dInv', 'dw', 'i', 'pi', 'GDPSPF', 'CPISPF', 'CPIMICH', 'pi4']

# The nine estimation observables, in order.
OUTPUT_OBS = ['dy', 'dc', 'dInv', 'hours', 'dw', 'i', 'pi', 'CPISPF', 'CPIMICH']

# Calibrated behavioural parameters for the fixed-expectations model (Etype=4);
# hard-coded in the original notebook (theta, theta_prof, gamma0, gamma0_prof).
X0_DYN_BEHAVE_FIXED = [1 - 1 / (1 + 0.655),
                       1 - 1 / (1 + 0.5 * (0.1955 + 0.67167)),
                       -0.096,
                       -0.5 * (0.117 + 0.1795)]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data():
    """Load the observable series used in estimation and the figures.

    Returns a dict with:
        data_obs   : (To, 9) ndarray of the nine observables (OUTPUT_OBS order)
        output_obs : list[str] of observable names
        glist      : list[str] of model-output names (see GLIST)
    """
    dt_sw = pd.read_csv(config.DATA / 'SWdata_g.csv')
    # SWdata_g_ext appends the survey forecast-error series; merge on date.
    dt_sw_ext = pd.read_csv(config.DATA / 'SWdata_g_ext.csv')
    dt_sw = pd.merge(dt_sw, dt_sw_ext[['date', 'FE_pgdp_04', 'FE_px1']],
                     how='left', on='date')

    data = dt_sw.drop(['qdate', 'date'], axis=1)
    data = data.rename(columns={'it': 'i', 'pit': 'pi',
                                'pgdp_04': 'CPISPF', 'px1': 'CPIMICH'})
    data_obs = data[OUTPUT_OBS].to_numpy()

    return dict(data_obs=data_obs, output_obs=OUTPUT_OBS, glist=GLIST)


# ---------------------------------------------------------------------------
# Model assembly
# ---------------------------------------------------------------------------
def build_model():
    """Assemble the two-asset HANK model and the household Jacobians.

    Returns (hank2a, ss0_mjmh, Jk, Fk, blockids).
    """
    ss0_mjmh = pkl.load(open(config.DATA / 'ss0_mjmh.pkl', 'rb'))

    HH2a = hh2a_simple_new.add_hetinputs([make_grid2a_simple, make_intercepts])
    HH2a1 = HH2a.add_hetoutputs([labor_supply_2a, assetDemand, hatmaker])

    (capital_firm, firm, illiquid_lom_new, distribution_policy, xexp_maker,
     fund, monetary, asset_pricing_2a, fiscal_2a, pcs, mkt_clearing_2a_dyn,
     VARMAshocks, forecast_block) = dynamic_blocks(ss0_mjmh)

    producer_side = combine([firm, capital_firm])
    producer_side_solved = producer_side.solved(
        unknowns={'K': ss0_mjmh['K'], 'I': ss0_mjmh['I'], 'Q': ss0_mjmh['Q']},
        targets={'K_res', 'I_res', 'Q_res'}, solver='broyden_custom')

    illiquid_asset = combine([illiquid_lom_new, distribution_policy, xexp_maker])
    illiquid_asset_solved = illiquid_asset.solved(
        unknowns={'X': ss0_mjmh['X']}, targets={'X_res'}, solver='broyden_custom')

    blocks = [HH2a1, producer_side_solved, illiquid_asset_solved, df_shocker,
              fund, monetary, asset_pricing_2a, fiscal_2a, pcs,
              mkt_clearing_2a_dyn, VARMAshocks, forecast_block]
    hank2a = create_model(blocks, name="Two-Asset HANK")

    # Household Jacobian and fake-news matrix, evaluated with expectations
    # frictions switched off (they enter later through update_G / the ss dict).
    for key in ('theta', 'theta_prof', 'gamma0', 'gamma0_prof'):
        ss0_mjmh[key] = 0.0
    Jk, Fk = HH2a1.jacobianplusF2(ss0_mjmh, HHPRICELIST, T=config.T)

    def _blockid(name):
        for i, b in enumerate(hank2a.blocks):
            if b.name == name:
                return i
        return len(hank2a.blocks)

    blockids = [_blockid('pcs'),
                _blockid('firm_to_capital_firm_combined_solved'),
                _blockid('fund'),
                _blockid('forecast_block')]

    return hank2a, ss0_mjmh, Jk, Fk, blockids


# ---------------------------------------------------------------------------
# Parameter vectors -> updated steady-state dicts
# ---------------------------------------------------------------------------
def update_ss(ss, shocks, dyn, Etype, fixed=()):
    """Return a copy of ``ss`` with shock and dynamic parameters overwritten.

    ``shocks`` holds the 16 (or 18) shock-process parameters and ``dyn`` the 4
    (or 8) dynamic/behavioural parameters, laid out exactly as in the estimated
    vectors.  ``Etype`` selects which behavioural parameters are read.
    """
    ss = copy.deepcopy(ss)
    (ss['rho_C'], ss['rho_r'], ss['rho_g'], ss['rho_z'], ss['rho_rp'],
     ss['rho_p'], ss['rho_w']) = shocks[0:7]
    (ss['sigma_C'], ss['sigma_r'], ss['sigma_g'], ss['sigma_z'], ss['sigma_rp'],
     ss['sigma_p'], ss['sigma_w']) = shocks[7:14]
    ss['theta_p'], ss['theta_w'] = shocks[14:16]
    ss['psi'], ss['rhom'], ss['zeta_p'], ss['zeta_w'] = dyn[0:4]

    if Etype == 4:                                   # fixed behavioural
        ss['theta'], ss['theta_prof'], ss['gamma0'], ss['gamma0_prof'] = fixed
    if Etype in (1, 5):                              # estimated behavioural
        ss['theta'], ss['theta_prof'], ss['gamma0'], ss['gamma0_prof'] = dyn[4:8]

    if Etype == 1:                                   # survey-expectation shocks
        ss['sigma_Mich'], ss['sigma_SPF'] = shocks[16:18]
    else:
        ss['sigma_Mich'] = ss['sigma_SPF'] = 1e-4

    return ss


def _load_mode(name):
    """Load a mode-search pickle and return its parameter vector ``x``."""
    return pkl.load(open(config.DATA / name, 'rb')).x


# Specification of the four expectations regimes shown in the paper.  Each entry
# is (mode-search pickle, number of shock parameters, Etype).  The dynamic /
# behavioural parameters are the remainder of the vector (``x[n_shocks:]``).
REGIME_SPECS = {
    'RE':             ('modesearch_redform_dyn_RE.pkl',              16, 3),
    'behave':         ('modesearch_redform_dyn_fixed.pkl',          16, 4),
    'behave_est':     ('modesearch_redform_dyn_sticky_extrap_FE.pkl',  18, 1),
    'behave_est_noE': ('modesearch_redform_dyn_sticky_extrap_noE.pkl', 16, 5),
}

# Human-readable labels (used in the notebook / figure legends).
REGIME_LABELS = {
    'RE':             'Rational expectations',
    'behave':         'Behavioural (fixed)',
    'behave_est':     'Behavioural (estimated, with survey data)',
    'behave_est_noE': 'Behavioural (estimated, no survey data)',
}


# ---------------------------------------------------------------------------
# Solved-model container
# ---------------------------------------------------------------------------
@dataclass
class Models:
    """Everything the figure scripts need from a solved model set."""
    hank2a: object
    ss0_mjmh: object
    # Steady-state / parameter dicts, one per regime.
    ss: dict = field(default_factory=dict)
    # GE Jacobians, one per regime (keys: RE, behave, behave_est, behave_est_noE,
    # behave_noextrap, behave_est_noextrap).
    G: dict = field(default_factory=dict)
    # Cached solver inputs (household Jacobian, fake-news matrix, block indices).
    Jk: object = None
    Fk: object = None
    blockids: list = None


def new_models():
    """Build the model and return an (unsolved) :class:`Models` container.

    This performs the one-off, expensive setup (steady state, block assembly and
    the household Jacobian ``Jk`` / fake-news matrix ``Fk``); the per-regime GE
    Jacobians are filled in afterwards by :func:`solve_regime`.
    """
    hank2a, ss0_mjmh, Jk, Fk, blockids = build_model()
    return Models(hank2a=hank2a, ss0_mjmh=ss0_mjmh,
                  Jk=Jk, Fk=Fk, blockids=blockids)


def solve_regime(m, name):
    """Solve one expectations regime and store its ``ss`` and ``G`` on ``m``.

    ``name`` is a key of :data:`REGIME_SPECS`.  Reads the estimated parameters,
    writes them into a fresh steady-state dict (``update_ss``) and solves the
    behavioural GE Jacobian (``update_G``).  Returns the solved ``G``.
    """
    fname, n_shocks, Etype = REGIME_SPECS[name]
    x = _load_mode(fname)
    shocks, dyn = x[:n_shocks], x[n_shocks:]
    fixed = X0_DYN_BEHAVE_FIXED if Etype == 4 else ()

    ss = update_ss(m.ss0_mjmh, shocks, dyn, Etype=Etype, fixed=fixed)
    G = update_G(np.concatenate([shocks, dyn]), m.hank2a, UNKNOWNS, TARGETS,
                 EXOGENOUS, m.Jk, m.Fk, ss, config.T,
                 blockids=m.blockids, Etype=Etype)
    m.ss[name], m.G[name] = ss, G
    return G


def solve_models():
    """Convenience wrapper: build the model and solve all four regimes.

    Returns a populated :class:`Models` instance.  Solving each regime calls the
    behavioural GE solver ``update_G`` once; this is the slow step.  (The
    notebook performs these steps individually; this wrapper is for scripted use.)
    """
    m = new_models()
    for name in REGIME_SPECS:
        solve_regime(m, name)
    return m


def solve_noextrap(m):
    """Solve the two "no-extrapolation" counterfactuals used in the decomposition
    figures (extrapolation coefficients ``gamma0``/``gamma0_prof`` set to zero).

    Adds keys ``behave_noextrap`` and ``behave_est_noextrap`` to ``m.G``.
    """
    hank2a, Jk, Fk, blockids = m.hank2a, m.Jk, m.Fk, m.blockids

    # Fixed-behavioural model without extrapolation.
    ss = copy.deepcopy(m.ss['behave'])
    ss['gamma0'] = ss['gamma0_prof'] = 0.0
    x = _load_mode('modesearch_redform_dyn_fixed.pkl')
    m.G['behave_noextrap'] = update_G(
        np.concatenate([x[:16], x[16:20]]), hank2a, UNKNOWNS, TARGETS, EXOGENOUS,
        Jk, Fk, ss, config.T, blockids=blockids, Etype=4)

    # Estimated-behavioural model without extrapolation.
    ss = copy.deepcopy(m.ss['behave'])
    ss['gamma0'] = ss['gamma0_prof'] = 0.0
    x = _load_mode('modesearch_redform_dyn_sticky_extrap_FE.pkl')
    dyn = copy.deepcopy(x[18:26])
    dyn[6] = dyn[7] = 0.0  # zero the estimated extrapolation coefficients
    m.G['behave_est_noextrap'] = update_G(
        np.concatenate([x[:18], dyn]), hank2a, UNKNOWNS, TARGETS, EXOGENOUS,
        Jk, Fk, ss, config.T, blockids=blockids, Etype=1)

    return m

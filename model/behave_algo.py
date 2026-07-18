"""
Behavioural-expectations algorithm  (the core contribution of the paper).
================================================================================

This module turns a *full-information rational-expectations* (FIRE) sequence-space
Jacobian into a **behavioural** one in which agents form expectations with

    * infrequent updating  ("stickiness" / inattention),  and
    * extrapolation         (over- or under-reaction to recent news).

It operates on the objects produced by the sequence-space Jacobian (SSJ) toolkit
of Auclert, Bardóczy, Rognlie & Straub (2021):

    Jk[o][i]   the FIRE Jacobian:   d(output o at t) / d(input i at s)
    Fk[o][i]   the *fake-news matrix* of Auclert et al.: the part of Jk[o][i]
               driven purely by *news* — i.e. by expectations at date 0 about the
               future path of input i.  (Jk = F propagated forward; behavioural
               expectations act on exactly this news channel.)

The central routine is :func:`redform_jacob`, which every behavioural block in
the model calls.  It rebuilds each output's response to a set of "price" inputs
that agents forecast (``p``) by reweighting the fake-news matrix; inputs *not* in
``p`` keep their FIRE response.  This is the object other projects will want to
reuse: given ``Jk``, ``Fk`` and two behavioural parameters it returns a drop-in
behavioural Jacobian.

Parameter conventions
---------------------
``theta`` in [0, 1)  – inattention: the probability an agent does *not* update
                       information this period (Calvo-style).
``delta``            – the same friction reparameterised, ``delta = theta/(1-theta)``,
                       so that ``vdelta = 1/(1+delta) = 1 - theta`` is the
                       per-period updating intensity.  ``redform_jacob`` takes
                       ``delta`` (the caller, ``update_G``, converts from theta).
``gamma``            – extrapolation coefficient (0 = pure stickiness; the sign
                       controls over- vs under-reaction of forecasts to news).

Building blocks
---------------
``calc_news_eff``   – geometric diffusion weights of a news shock under sticky
                      updating  (the stickiness channel; ``gamma`` plays no role).
``calc_extrap_eff`` – weights with which the impact response feeds the *level* of
                      forecasts, scaled by the extrapolation coefficient
                      (the extrapolation channel).
``compute_Jbehave`` – combines the two into the behavioural Jacobian.

For reference, the pure-stickiness special case (``gamma = 0``) is the sticky-
expectations operator of Auclert et al.'s "Micro Jumps, Macro Humps" (appendix
D3), implemented directly here as :func:`makesticky` / :func:`stick_jacob_sel`.
"""

from numba import njit, prange
import copy
import numpy as np


# =============================================================================
# Sticky expectations only  (the gamma = 0 special case)
# =============================================================================
# Direct implementation of the sticky-expectations operator of Auclert, Rognlie
# & Straub, "Micro Jumps, Macro Humps" (appendix D3): each period only a fraction
# (1 - theta) of agents update, so news diffuses geometrically into the Jacobian.

@njit
def makesticky(theta, x):
    """Apply the sticky-expectations operator to a single Jacobian block ``x``.

    ``theta`` is the probability of *not* updating.  The impact column (s = 0) is
    unaffected (it is not a news term); every news column is smoothed by the
    recursion  ``x_sticky[t, s] = theta * x_sticky[t-1, s-1] + (1-theta) * x[t, s]``.
    """
    xsticky = x * 0

    xsticky[:, 0] = x[:, 0]
    xsticky[0, 1:x.shape[1]] = (1 - theta) * x[0, 1:x.shape[1]]

    for t in range(1, x.shape[0]):
        for s in range(1, x.shape[1]):
            xsticky[t, s] = theta * xsticky[t - 1, s - 1] + (1 - theta) * x[t, s]

    return xsticky


def stick_jacob_sel(J, theta, selp, **kwargs):
    """Sticky-expectations Jacobian for a *selected* set of inputs ``selp``.

    Returns a copy of ``J`` in which the response to each input in ``selp`` is
    made sticky via :func:`makesticky`; responses to all other inputs are left at
    their FIRE values.  ``selected_outputs`` may be passed to restrict which
    outputs are transformed (default: all outputs of ``J``).
    """
    if 'selected_outputs' in kwargs:
        selected_outputs = kwargs['selected_outputs']
    else:
        selected_outputs = J.outputs

    Jsticky = copy.deepcopy(J)

    for i in selected_outputs:
        for j in J.inputs:
            if j in selp:
                Jsticky[i][j] = makesticky(theta, J[i][j])
            else:
                Jsticky[i][j] = J[i][j]
    return Jsticky


# =============================================================================
# Behavioural expectations = stickiness + extrapolation
# =============================================================================

@njit
def calc_extrap_eff(T, gamma, delta, Trunc=20, TruncDecay=0.86):
    """Extrapolation weights: contribution of the *impact* response (y0) to the
    forecast of the outcome ``s`` periods out, as seen at each date ``t``.

    Returns ``forcwgt_y0`` of shape (T, T).  Row 0 is set from the extrapolation
    coefficient ``gamma`` (with a truncation after ``Trunc`` periods, beyond which
    agents are assumed to expect a geometric return to steady state at rate
    ``TruncDecay``); later rows propagate that impact forward through lagged
    forecasts at the updating rate ``delta*vdelta``.  ``gamma = 0`` gives an
    all-zero matrix, i.e. no extrapolation.
    """
    vdelta = 1 / (1 + delta)

    # forcwgt_y0[t, s]: contribution of y0 to the forecast of p_s made at time t.
    forcwgt_y0 = np.zeros((T, T))
    forcwgt_y0[0, 0] = 1
    # Impact feeds forecasts up to the truncation horizon; beyond Trunc agents
    # expect a decaying return to steady state.
    forcwgt_y0[0, 1:Trunc] = -gamma * vdelta
    forcwgt_y0[0, Trunc:T - 1] = -gamma * vdelta * np.power(TruncDecay, np.arange(T - Trunc - 1))

    # After period 0, y0 contributes only through the agent's lagged forecasts.
    for t in range(1, T):
        forcwgt_y0[t, t + 1:T] = delta * vdelta * forcwgt_y0[t - 1, t + 1:T]
        forcwgt_y0[t, 1:T - t] = forcwgt_y0[t, t + 1:T]
    return forcwgt_y0


@njit
def calc_news_eff(T, delta):
    """News-diffusion weights under sticky updating (the stickiness channel).

    With updating intensity ``vdelta = 1/(1+delta)``, a piece of news diffuses
    geometrically:  ``deltaseq[k] = vdelta * (delta*vdelta)**k``.  The cumulative
    weight ``fts0[t] = sum_{k<=t} deltaseq[k]`` is how much of a date-0 news shock
    has been incorporated into forecasts by horizon ``t``.
    """
    vdelta = 1 / (1 + delta)

    deltaseq = vdelta * np.power(delta * vdelta, np.arange(T - 1))

    fts0 = np.zeros(T)
    for t in range(0, T):
        fts0[t] = np.sum(deltaseq[0:t + 1])   # cumulative news absorbed by horizon t
    return fts0, deltaseq


@njit(parallel=True)
def compute_Jbehave(Fkin, fts0, extrap_effg):
    """Combine the news-diffusion and extrapolation channels into one behavioural
    Jacobian block.

    For each (t, s), summing over the updating lag ``k``:
        * ``k <  s``  – *news* channel: the fake-news response ``Fkin[t-k, s-k]``
                        weighted by how much news has diffused, ``fts0[k]``;
        * ``k >= s``  – *extrapolation* channel: ``extrap_effg[k-s, t-k]``, the
                        pre-multiplied extrapolation weights (``extrap_eff @ Fkin.T``).
    """
    T = Fkin.shape[0]
    Jkg = np.zeros(Fkin.shape)
    for t in prange(T):
        for s in prange(0, T):
            for k in range(0, t + 1):
                if k < s:
                    Jkg[t, s] += Fkin[t - k, s - k] * fts0[k]
                else:
                    Jkg[t, s] += extrap_effg[k - s, t - k]
    return Jkg


def redform_jacob(Jk, Fk, p, gamma, delta, Trunc=20):
    """Build a behavioural (sticky + extrapolative) Jacobian from a FIRE one.

    Parameters
    ----------
    Jk : JacobianDict         FIRE Jacobian (its FIRE values are kept for any
                              input not in ``p``).
    Fk : JacobianDict         fake-news matrix for the same block.
    p  : list[str]            the "price" inputs agents form expectations over;
                              only these are made behavioural.
    gamma : float             extrapolation coefficient (0 = pure stickiness).
    delta : float             updating friction, ``delta = theta/(1-theta)``.
    Trunc : int               horizon after which the impact response is assumed
                              to decay back to steady state (see calc_extrap_eff).

    Returns
    -------
    JacobianDict — a deep copy of ``Jk`` with each output's response to the
    inputs in ``p`` replaced by its behavioural counterpart.
    """
    Jkout = copy.deepcopy(Jk)
    T = Fk[Jk.outputs[0]][Jk.inputs[0]].shape[0]

    # The two channels, computed once and reused for every output.
    fts0, deltaseq = calc_news_eff(T, delta)
    extrap_eff = calc_extrap_eff(T, gamma, delta, Trunc=Trunc)

    for i in Fk.outputs:
        for j in p:                       # only the selected price inputs
            # A missing (i, j) fake-news block just leaves the FIRE value in
            # place — important e.g. for the discount-factor shock.
            try:
                Jkout[i][j] = compute_Jbehave(Fk[i][j], fts0, extrap_eff @ Fk[i][j].T)
            except Exception:
                pass

    return Jkout

# Replication: *Generalised Expectations* (Lenney & Rosso)

This folder reproduces every **main-text figure** of the working paper. The
empirical work and Bayesian estimation that produced the model inputs are **not**
re-run here; their outputs are shipped in `data/` and the model is re-solved at
the estimated parameters to draw the figures.

## ⭐ The behavioural-expectations algorithm — `model/behave_algo.py`

The **core contribution of the paper** is the algorithm that turns a standard
full-information rational-expectations (FIRE) sequence-space Jacobian into a
**behavioural** one with *infrequent updating* (stickiness/inattention) and
*extrapolation*. It lives in [`model/behave_algo.py`](model/behave_algo.py).

The entry point is **`redform_jacob(Jk, Fk, p, gamma, delta)`**: given the FIRE
Jacobian `Jk` and its *fake-news matrix* `Fk` (both produced by the
[`sequence-jacobian`](https://github.com/shade-econ/sequence-jacobian) toolkit),
a list of "price" inputs `p` that agents forecast, and two behavioural parameters
— `gamma` (extrapolation) and `delta = theta/(1-theta)` (updating friction, where
`theta` is inattention) — it returns a **drop-in behavioural Jacobian**. Setting
`gamma = 0` recovers pure sticky expectations (the `makesticky` /
`stick_jacob_sel` special case, à la Auclert-Rognlie-Straub "Micro Jumps, Macro
Humps"). The module docstring documents the two channels (news diffusion and
extrapolation) and the parameter conventions in full.

In this package `redform_jacob` is applied to every behavioural block by
`update_G` (in `model/aux_mcmc_fns.py`), which is called once per expectations
regime in step 3 of the notebook.

**New to the algorithm?** [`behave_algo_krusell_smith.ipynb`](behave_algo_krusell_smith.ipynb)
is a short, self-contained tutorial that applies `redform_jacob` to the textbook
Krusell–Smith model (from the `sequence-jacobian` teaching example) — no changes
to the SSJ toolkit are needed. The recipe is the same four steps used for the
full HANK model:

1. Solve the steady state as usual.
2. Take the household block's FIRE Jacobian `Jk` with `block.jacobian(...)` and
   recover its fake-news matrix `Fk` with `JtoFdict`.
3. Turn it into a behavioural Jacobian with a single call to
   `redform_jacob(Jk, Fk, ['r', 'w'], gamma, delta)`.
4. Hand that Jacobian back to `solve_jacobian` via `Js={'household': ...}` and
   read off any impulse response.

The notebook plots the consumption response to a 1% TFP shock under three
regimes — rational expectations, pure stickiness (`gamma = 0`), and stickiness +
extrapolation (`gamma < 0`) — showing the undershoot-then-overshoot pattern that
is the focus of the paper, and writes it to
`figures/ks_behavioural_consumption.pdf`. It is the quickest way to see how to
use the algorithm in your own project.

## Quick start

```bash
pip install -r requirements.txt
jupyter notebook main_figures.ipynb   # then Kernel -> Restart & Run All
```

`main_figures.ipynb` is the entry point: it builds and solves the model, then
steps through the figures one at a time (each cell displays a figure inline and
writes the corresponding PDF to `figures/`). The model solve — dominated by the
one-off household-Jacobian computation — takes a few minutes; the first, purely
analytical figure (dynamic overshooting) runs instantly without it.

## Figures produced

| File | Paper figure |
|------|--------------|
| `dynamic_overshooting.pdf` | Dynamic overshooting with a hump-shaped IRF |
| `fig_irfdecomp.pdf`, `fig_irfdecomp_est.pdf` | Extrapolation contribution to a monetary-policy shock |
| `fig_lp_irf.pdf` | Dynamic response of forecast errors to an inflation innovation |
| `fig_rmse_1.pdf` | Model forecast errors (RMSE by horizon) |
| `fig_acf_comparison.pdf` | Model autocorrelation functions |
| `fig_irf_comparison.pdf`, `fig_irf_comparison_BS.pdf` | Impulse responses to a monetary-policy shock |

(Appendix figures are intentionally out of scope.)

## Layout

```
Replication/
├── main_figures.ipynb     # entry point — build the model, then draw each figure
├── behave_algo_krusell_smith.ipynb  # tutorial: behave_algo on a simple KS model
├── requirements.txt
├── replication/           # figure-generation code (this project)
│   ├── config.py             # paths and constants
│   ├── model_setup.py        # build & solve the HANK model at estimated params
│   ├── moments.py            # shared helpers (MA rep, shock backing-out, sim)
│   ├── fig_overshooting.py   # dynamic_overshooting.pdf
│   ├── fig_irf_decomp.py     # fig_irfdecomp[_est].pdf
│   ├── fig_forecast_errors.py# fig_lp_irf.pdf
│   ├── fig_model_fit.py      # fig_rmse_1.pdf, fig_acf_comparison.pdf
│   └── fig_irf_comparison.py # fig_irf_comparison[_BS].pdf
├── model/                 # HANK model source (from MJMH_HANK)
│   ├── behave_algo.py        # ⭐ behavioural-expectations algorithm (see above)
│   ├── MJMH_steadystate.py, MJMH_dynamics.py, Inattentive_HH_MJMH.py
│   ├── aux_fns.py, aux_mcmc_fns.py   # model wiring; aux_mcmc_fns.update_G applies behave_algo
│   └── toolkit/              # sequence-space Jacobian helpers
├── data/                  # input data (copied; not regenerated here)
│   ├── ss0_mjmh.pkl          # pre-computed steady state
│   ├── modesearch_redform_dyn_*.pkl   # estimated parameter vectors
│   ├── SWdata_g.csv, SWdata_g_ext.csv # observable time series
│   ├── IRF_RomerRomer_data.txt        # Romer-Romer empirical IRFs
│   └── BSirfsq.csv                     # Bauer-Swanson empirical IRFs
└── figures/               # output (created on first run)
```

## What the inputs are

* **`ss0_mjmh.pkl`** — the model steady state (from the household calibration).
* **`modesearch_redform_dyn_{RE,fixed,sticky_extrap_FE,sticky_extrap_noE}.pkl`** —
  posterior-mode parameter vectors for the four expectations regimes
  (rational expectations; fixed behavioural; estimated behavioural with survey
  data; estimated behavioural without survey data).
* **`SWdata_g.csv` / `SWdata_g_ext.csv`** — the nine observable series (and the
  appended survey forecast-error series) used in estimation.
* **`IRF_RomerRomer_data.txt` / `BSirfsq.csv`** — the empirical monetary-policy
  IRF targets and their confidence bands.

The `model/` directory is a copy of the model source from `MJMH_HANK/`; it is
included verbatim so the package is self-contained.

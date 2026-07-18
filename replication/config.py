"""Shared paths and constants for the replication package.

All figure scripts import ``DATA``, ``FIGDIR`` and ``T`` from here so that the
location of the input data and the output figures is defined in exactly one
place.  ``model/`` (the copied HANK model source) is added to ``sys.path`` on
import so that the un-modified model modules resolve their flat imports
(``from MJMH_steadystate import ...`` etc.).
"""
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Directory layout (everything is relative to the Replication/ root)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"          # copied input data (pickles + csv)
MODEL = ROOT / "model"        # copied HANK model source
FIGDIR = ROOT / "figures"     # output directory for the PDF figures

FIGDIR.mkdir(exist_ok=True)

# Make the copied model modules importable by their flat module names.
if str(MODEL) not in sys.path:
    sys.path.insert(0, str(MODEL))

# ---------------------------------------------------------------------------
# Model constants (mirrors the notebook ``main_irf_properties.ipynb``)
# ---------------------------------------------------------------------------
# Truncation horizon for the sequence-space Jacobians / impulse responses.
T = 400

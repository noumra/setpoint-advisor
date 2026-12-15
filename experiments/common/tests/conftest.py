"""Tests of the shared experiment code. Run: ``pytest experiments/common/tests`` from the repository root.

Generic values only: the experiment configs in ``common/configs/`` or synthetic configs built here.
"""

from __future__ import annotations

import sys
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[2]
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

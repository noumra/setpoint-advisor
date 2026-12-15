"""Safe Bayesian optimisation engine: the method and its simulation loop, ``run_bo``."""

from .config import EngineConfig, load_config
from .errors import ConfigError, EngineError
from .loop import run_bo
from .trials import TrialLog, TrialRecord

__version__ = "0.1.0"

__all__ = [
    "ConfigError",
    "EngineConfig",
    "EngineError",
    "TrialLog",
    "TrialRecord",
    "load_config",
    "run_bo",
]

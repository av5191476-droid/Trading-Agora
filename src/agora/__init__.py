"""Agora: simulación y validación de estrategias con teoría de juegos."""
from .costs import Costs
from .data import Panel, synthetic
from .engine import Result, run, run_many, to_targets
from .optimize import allocate

__version__ = "0.1.0"
__all__ = ["Costs", "Panel", "synthetic", "Result", "run", "run_many", "to_targets", "allocate"]

"""Micro-to-macro tools for delayed nonlocal stochastic-agent models.

The package implements the deterministic closure, linear dispersion, Gaussian
response spectrum, agent and mean-field simulators, and the confirmatory
finite-size analyses used in the accompanying manuscript. Three presets (NTIDE,
neural field, and contagion) probe the scope of the closure.
"""
from . import model, disp, sim, observ
from .model import ntide, neuralfield, contagion, PRESETS, Model

__all__ = ["model", "disp", "sim", "observ",
           "ntide", "neuralfield", "contagion", "PRESETS", "Model"]

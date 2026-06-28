"""nlfield -- micro-to-macro closure for delayed nonlocal field models.

A model-agnostic implementation of the van Kampen closure, finite-size
fluctuation law, supercritical-Hopf identification, annealed-delay edge and
front universality for the class of scalar stochastic agent models with
instantaneous local excitation and delayed nonlocal inhibition. Three canonical
presets (NTIDE, neural field, contagion) instantiate the transferable validity
map.
"""
from . import model, disp, sim, observ
from .model import ntide, neuralfield, contagion, PRESETS, Model

__all__ = ["model", "disp", "sim", "observ",
           "ntide", "neuralfield", "contagion", "PRESETS", "Model"]

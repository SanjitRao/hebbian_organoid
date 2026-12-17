"""Hebbian organoid: a spiking recurrent network trained by closed-loop feedback."""
from .config import Config
from .experiment import Experiment

__all__ = ["Config", "Experiment"]

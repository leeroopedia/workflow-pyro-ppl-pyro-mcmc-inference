"""
Reproducibility utilities for MCMC experiments.
"""

import logging

import torch
import pyro

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible MCMC sampling.

    Sets seeds for PyTorch, Pyro, and Python's built-in random module.

    Args:
        seed: Integer seed value.
    """
    torch.manual_seed(seed)
    pyro.set_rng_seed(seed)
    logger.info("Random seed set to %d", seed)

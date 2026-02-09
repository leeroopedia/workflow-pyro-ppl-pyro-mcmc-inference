"""
MCMC kernel factory functions.

Provides convenient constructors for NUTS and HMC kernels with
sensible defaults and validation.
"""

import logging
from typing import Any, Callable, Optional

from pyro.infer.mcmc import NUTS, HMC

logger = logging.getLogger(__name__)


def create_nuts_kernel(
    model: Callable,
    step_size: float = 1.0,
    adapt_step_size: bool = True,
    adapt_mass_matrix: bool = True,
    full_mass: bool = False,
    target_accept_prob: float = 0.8,
    max_tree_depth: int = 10,
    jit_compile: bool = False,
    max_plate_nesting: Optional[int] = None,
    **kwargs: Any,
) -> NUTS:
    """Create a NUTS (No-U-Turn Sampler) kernel.

    NUTS automatically adapts the trajectory length during sampling, making
    it the recommended kernel for most continuous models.

    Args:
        model: Pyro model callable.
        step_size: Initial step size for the leapfrog integrator.
        adapt_step_size: Whether to adapt step size during warmup via
            dual averaging.
        adapt_mass_matrix: Whether to adapt the mass matrix during warmup
            via the Welford algorithm.
        full_mass: If ``True``, use a dense mass matrix instead of diagonal.
        target_accept_prob: Target acceptance probability for step size
            adaptation. Higher values yield smaller steps (more robust
            but slower sampling).
        max_tree_depth: Maximum depth of the NUTS tree. Limits the number
            of leapfrog steps per transition to ``2^max_tree_depth``.
        jit_compile: Whether to JIT-compile the potential energy computation.
        max_plate_nesting: Maximum depth of nested ``pyro.plate`` contexts.
        **kwargs: Additional keyword arguments passed to ``NUTS``.

    Returns:
        Configured NUTS kernel instance.
    """
    logger.info(
        "Creating NUTS kernel (target_accept_prob=%.2f, max_tree_depth=%d)",
        target_accept_prob,
        max_tree_depth,
    )

    kernel = NUTS(
        model,
        step_size=step_size,
        adapt_step_size=adapt_step_size,
        adapt_mass_matrix=adapt_mass_matrix,
        full_mass=full_mass,
        target_accept_prob=target_accept_prob,
        max_tree_depth=max_tree_depth,
        jit_compile=jit_compile,
        max_plate_nesting=max_plate_nesting,
        **kwargs,
    )

    return kernel


def create_hmc_kernel(
    model: Callable,
    step_size: float = 1.0,
    num_steps: Optional[int] = None,
    trajectory_length: Optional[float] = None,
    adapt_step_size: bool = True,
    adapt_mass_matrix: bool = True,
    full_mass: bool = False,
    target_accept_prob: float = 0.8,
    jit_compile: bool = False,
    max_plate_nesting: Optional[int] = None,
    **kwargs: Any,
) -> HMC:
    """Create an HMC (Hamiltonian Monte Carlo) kernel.

    HMC requires specifying the trajectory length or number of leapfrog
    steps, unlike NUTS which adapts automatically. Use HMC when you have
    domain knowledge about the appropriate trajectory length.

    Args:
        model: Pyro model callable.
        step_size: Initial step size for the leapfrog integrator.
        num_steps: Number of leapfrog steps per sample. Mutually exclusive
            with ``trajectory_length``.
        trajectory_length: Total trajectory length. Defaults to ``2 * pi``
            if neither ``num_steps`` nor ``trajectory_length`` is specified.
        adapt_step_size: Whether to adapt step size during warmup.
        adapt_mass_matrix: Whether to adapt the mass matrix during warmup.
        full_mass: If ``True``, use a dense mass matrix.
        target_accept_prob: Target acceptance probability.
        jit_compile: Whether to JIT-compile the potential energy computation.
        max_plate_nesting: Maximum depth of nested ``pyro.plate`` contexts.
        **kwargs: Additional keyword arguments passed to ``HMC``.

    Returns:
        Configured HMC kernel instance.
    """
    logger.info("Creating HMC kernel (step_size=%.4f)", step_size)

    hmc_kwargs = dict(
        model=model,
        step_size=step_size,
        adapt_step_size=adapt_step_size,
        adapt_mass_matrix=adapt_mass_matrix,
        full_mass=full_mass,
        target_accept_prob=target_accept_prob,
        jit_compile=jit_compile,
        max_plate_nesting=max_plate_nesting,
        **kwargs,
    )

    if num_steps is not None:
        hmc_kwargs["num_steps"] = num_steps
    if trajectory_length is not None:
        hmc_kwargs["trajectory_length"] = trajectory_length

    kernel = HMC(**hmc_kwargs)

    return kernel

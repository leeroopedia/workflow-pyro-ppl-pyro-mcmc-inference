"""Tests for MCMC inference components."""

import torch
import pyro
import pyro.distributions as dist

from src.inference.kernels import create_nuts_kernel, create_hmc_kernel


def simple_model(x):
    """A trivial model for testing kernel creation."""
    mu = pyro.sample("mu", dist.Normal(0.0, 1.0))
    pyro.sample("obs", dist.Normal(mu, 1.0), obs=x)


def test_create_nuts_kernel():
    """Verify NUTS kernel creation with default parameters."""
    kernel = create_nuts_kernel(simple_model)
    assert kernel is not None
    assert hasattr(kernel, "sample")


def test_create_hmc_kernel():
    """Verify HMC kernel creation with default parameters."""
    kernel = create_hmc_kernel(simple_model)
    assert kernel is not None
    assert hasattr(kernel, "sample")


def test_create_nuts_kernel_custom_params():
    """Verify NUTS kernel accepts custom parameters."""
    kernel = create_nuts_kernel(
        simple_model,
        target_accept_prob=0.9,
        max_tree_depth=8,
    )
    assert kernel is not None

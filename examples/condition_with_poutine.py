#!/usr/bin/env python3
"""
Example: Using poutine.condition for external data conditioning.

Shows how to condition a model on observed data using ``pyro.poutine.condition``
instead of passing ``obs=`` directly to ``pyro.sample``. This pattern is useful
when the model definition should be data-agnostic.

Usage:
    python examples/condition_with_poutine.py
"""

import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyro
import pyro.distributions as dist
import pyro.poutine as poutine
from pyro.infer import MCMC, NUTS, Predictive

from src.utils.reproducibility import set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def model(X: torch.Tensor) -> torch.Tensor:
    """Model without explicit obs= argument.

    This model defines the generative process without coupling
    to specific observed data, making it reusable across different
    datasets via poutine.condition.
    """
    num_features = X.shape[1]

    weight = pyro.sample(
        "weight",
        dist.Normal(torch.zeros(num_features), 5.0 * torch.ones(num_features)).to_event(1),
    )
    sigma = pyro.sample("sigma", dist.HalfNormal(2.0))

    mean = X @ weight

    with pyro.plate("data", X.shape[0]):
        obs = pyro.sample("obs", dist.Normal(mean, sigma))

    return obs


def main():
    set_seed(42)

    # Generate synthetic data
    true_weights = torch.tensor([3.0, -1.0])
    N = 100
    X = torch.randn(N, 2)
    y = X @ true_weights + 0.3 * torch.randn(N)

    # ---- Condition the model externally ----
    conditioned_model = poutine.condition(model, data={"obs": y})

    logger.info("Running NUTS on conditioned model...")
    nuts_kernel = NUTS(conditioned_model)
    mcmc = MCMC(nuts_kernel, num_samples=500, warmup_steps=200)
    mcmc.run(X)

    logger.info("\nPosterior Summary:")
    mcmc.summary(prob=0.9)

    posterior_samples = mcmc.get_samples()
    logger.info("Inferred weights: %s", posterior_samples["weight"].mean(dim=0))
    logger.info("True weights:     %s", true_weights)

    # ---- Posterior predictive using the unconditioned model ----
    predictive = Predictive(model, posterior_samples=posterior_samples)
    predictions = predictive(X)

    pred_mean = predictions["obs"].mean(dim=0)
    mae = (pred_mean - y).abs().mean()
    logger.info("\nPosterior predictive MAE: %.4f", mae.item())

    logger.info("Done!")


if __name__ == "__main__":
    main()

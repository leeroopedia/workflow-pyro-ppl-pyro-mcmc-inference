#!/usr/bin/env python3
"""
Example: Bayesian Linear Regression with NUTS.

Demonstrates the complete MCMC inference workflow:
1. Define a Bayesian linear regression model
2. Generate synthetic data with known ground truth
3. Run NUTS sampling
4. Inspect posterior summaries
5. Generate posterior predictive samples and evaluate accuracy

Usage:
    python examples/bayesian_linear_regression.py
"""

import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyro
import pyro.distributions as dist
from pyro.infer import MCMC, NUTS, Predictive

from src.utils.reproducibility import set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---- Step 1: Define the probabilistic model ----

def model(X: torch.Tensor, y: torch.Tensor = None) -> torch.Tensor:
    """Bayesian linear regression model.

    Priors:
        weight ~ Normal(0, 10)
        bias   ~ Normal(0, 10)
        sigma  ~ HalfNormal(5)

    Likelihood:
        y ~ Normal(X @ weight + bias, sigma)
    """
    num_features = X.shape[1]

    weight = pyro.sample(
        "weight",
        dist.Normal(torch.zeros(num_features), 10.0 * torch.ones(num_features)).to_event(1),
    )
    bias = pyro.sample("bias", dist.Normal(0.0, 10.0))
    sigma = pyro.sample("sigma", dist.HalfNormal(5.0))

    mean = X @ weight + bias
    pyro.deterministic("mean", mean)

    with pyro.plate("data", X.shape[0]):
        obs = pyro.sample("obs", dist.Normal(mean, sigma), obs=y)

    return obs


def main():
    set_seed(42)

    # ---- Step 2: Generate synthetic data ----
    true_weights = torch.tensor([1.0, -2.0, 0.5])
    true_bias = torch.tensor(1.0)
    true_sigma = torch.tensor(0.5)

    N = 200
    X = torch.randn(N, 3)
    y = X @ true_weights + true_bias + true_sigma * torch.randn(N)

    logger.info("True weights: %s", true_weights)
    logger.info("True bias: %.2f", true_bias.item())
    logger.info("True sigma: %.2f", true_sigma.item())
    logger.info("Data shape: X=%s, y=%s", X.shape, y.shape)

    # ---- Step 3: Select MCMC kernel (NUTS) ----
    nuts_kernel = NUTS(
        model,
        target_accept_prob=0.8,
        max_tree_depth=10,
    )

    # ---- Step 4: Configure MCMC sampler ----
    mcmc = MCMC(
        nuts_kernel,
        num_samples=500,
        warmup_steps=300,
        num_chains=1,
    )

    # ---- Step 5: Run the sampler ----
    logger.info("Running NUTS sampler...")
    mcmc.run(X, y)

    # ---- Step 6: Compute diagnostics ----
    logger.info("\nPosterior Summary:")
    mcmc.summary(prob=0.9)

    posterior_samples = mcmc.get_samples()
    logger.info("\nInferred weights: %s", posterior_samples["weight"].mean(dim=0))
    logger.info("Inferred bias: %.4f", posterior_samples["bias"].mean().item())
    logger.info("Inferred sigma: %.4f", posterior_samples["sigma"].mean().item())

    # ---- Step 7: Generate posterior predictive samples ----
    predictive = Predictive(model, posterior_samples=posterior_samples)
    predictions = predictive(X, None)

    pred_y = predictions["obs"].mean(dim=0)
    mae = (pred_y - y).abs().mean()
    logger.info("\nPosterior predictive MAE: %.4f", mae.item())

    logger.info("Done!")


if __name__ == "__main__":
    main()

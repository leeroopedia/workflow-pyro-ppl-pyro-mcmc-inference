#!/usr/bin/env python3
"""
Example: Eight Schools hierarchical model with NUTS.

The classic Eight Schools model from Rubin (1981) demonstrates hierarchical
Bayesian modeling. A treatment effect is estimated for 8 schools using
partial pooling via a shared hyperprior.

This example shows:
- Non-centered parameterization (recommended for HMC/NUTS)
- Using poutine.condition for external data conditioning
- Posterior predictive checking

Usage:
    python examples/eight_schools.py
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

# Eight Schools data (Rubin, 1981)
Y_OBS = torch.tensor([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
SIGMA = torch.tensor([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])


def model(sigma: torch.Tensor, y: torch.Tensor = None) -> torch.Tensor:
    """Eight Schools model (non-centered parameterization).

    mu    ~ Normal(0, 10)
    tau   ~ HalfCauchy(25)
    eta_j ~ Normal(0, 1)
    theta_j = mu + tau * eta_j
    y_j   ~ Normal(theta_j, sigma_j)
    """
    J = sigma.shape[0]

    mu = pyro.sample("mu", dist.Normal(torch.zeros(1), 10.0 * torch.ones(1)))
    tau = pyro.sample("tau", dist.HalfCauchy(scale=25.0 * torch.ones(1)))

    with pyro.plate("schools", J):
        eta = pyro.sample("eta", dist.Normal(torch.zeros(1), torch.ones(1)))
        theta = pyro.deterministic("theta", mu + tau * eta)
        obs = pyro.sample("obs", dist.Normal(theta, sigma), obs=y)

    return obs


def main():
    set_seed(0)

    logger.info("Eight Schools Model")
    logger.info("Observed effects: %s", Y_OBS)
    logger.info("Standard errors:  %s", SIGMA)

    # ---- Configure and run NUTS ----
    nuts_kernel = NUTS(model, target_accept_prob=0.8)
    mcmc = MCMC(
        nuts_kernel,
        num_samples=1000,
        warmup_steps=500,
        num_chains=1,
    )

    logger.info("Running NUTS sampler...")
    mcmc.run(SIGMA, Y_OBS)

    # ---- Diagnostics ----
    logger.info("\nPosterior Summary:")
    mcmc.summary(prob=0.9)

    posterior_samples = mcmc.get_samples()

    mu_mean = posterior_samples["mu"].mean().item()
    tau_mean = posterior_samples["tau"].mean().item()
    logger.info("\nHyperparameters:")
    logger.info("  mu (mean treatment effect):  %.2f", mu_mean)
    logger.info("  tau (between-school std):     %.2f", tau_mean)

    # ---- Posterior predictive ----
    predictive = Predictive(model, posterior_samples=posterior_samples)
    pred_samples = predictive(SIGMA, None)

    pred_mean = pred_samples["obs"].float().mean(dim=0)
    logger.info("\nPosterior predictive means per school:")
    for i in range(8):
        logger.info(
            "  School %d: predicted=%.2f, observed=%.2f",
            i + 1,
            pred_mean[i].item(),
            Y_OBS[i].item(),
        )

    logger.info("Done!")


if __name__ == "__main__":
    main()

"""
Eight Schools hierarchical model for MCMC inference.

Implements the classic Eight Schools model from Rubin (1981), a standard
benchmark for hierarchical Bayesian inference.
"""

from typing import Any, Dict, Optional

import torch
import pyro
import pyro.distributions as dist

from src.models.base import BaseModel


# Default Eight Schools dataset (Rubin, 1981)
DEFAULT_Y = torch.tensor([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
DEFAULT_SIGMA = torch.tensor([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])


class EightSchools(BaseModel):
    """Non-centered parameterization of the Eight Schools model.

    This uses the non-centered parameterization to avoid the funnel
    geometry that makes centered parameterizations difficult for HMC:

        mu    ~ Normal(0, 10)
        tau   ~ HalfCauchy(25)
        eta_j ~ Normal(0, 1)         for j = 1..J
        theta_j = mu + tau * eta_j   (deterministic)
        y_j   ~ Normal(theta_j, sigma_j)
    """

    def __call__(
        self,
        sigma: torch.Tensor,
        y: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run the Eight Schools model.

        Args:
            sigma: Known standard errors of shape ``(J,)``.
            y: Observed treatment effects of shape ``(J,)``. If ``None``,
               the observation site becomes a sample.

        Returns:
            Sampled or observed treatment effects.
        """
        J = sigma.shape[0]

        mu = pyro.sample("mu", dist.Normal(torch.zeros(1), 10.0 * torch.ones(1)))
        tau = pyro.sample("tau", dist.HalfCauchy(scale=25.0 * torch.ones(1)))

        with pyro.plate("schools", J):
            eta = pyro.sample("eta", dist.Normal(torch.zeros(1), torch.ones(1)))
            theta = pyro.deterministic("theta", mu + tau * eta)
            obs = pyro.sample("obs", dist.Normal(theta, sigma), obs=y)

        return obs

    def get_default_config(self) -> Dict[str, Any]:
        return {
            "description": "Eight Schools hierarchical model (non-centered)",
            "num_schools": 8,
        }

    def generate_synthetic_data(
        self, num_observations: int = 8, seed: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """Return the canonical Eight Schools dataset.

        Args:
            num_observations: Ignored (always 8 schools).
            seed: Ignored (fixed dataset).

        Returns:
            Dictionary with keys ``y`` and ``sigma``.
        """
        return {"y": DEFAULT_Y, "sigma": DEFAULT_SIGMA}

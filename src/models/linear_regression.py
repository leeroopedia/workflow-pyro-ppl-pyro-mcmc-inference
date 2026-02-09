"""
Bayesian linear regression model for MCMC inference.

Implements a standard Bayesian linear regression with configurable priors
on coefficients, intercept, and observation noise.
"""

from typing import Any, Dict, Optional

import torch
import pyro
import pyro.distributions as dist

from src.models.base import BaseModel


class BayesianLinearRegression(BaseModel):
    """Bayesian linear regression with Normal priors and Normal likelihood.

    Model specification:
        weight ~ Normal(0, weight_prior_scale)
        bias   ~ Normal(0, bias_prior_scale)
        sigma  ~ HalfNormal(sigma_prior_scale)
        obs    ~ Normal(X @ weight + bias, sigma)

    Args:
        weight_prior_scale: Scale of the Normal prior on regression weights.
        bias_prior_scale: Scale of the Normal prior on the intercept.
        sigma_prior_scale: Scale of the HalfNormal prior on observation noise.
    """

    def __init__(
        self,
        weight_prior_scale: float = 10.0,
        bias_prior_scale: float = 10.0,
        sigma_prior_scale: float = 5.0,
    ) -> None:
        self.weight_prior_scale = weight_prior_scale
        self.bias_prior_scale = bias_prior_scale
        self.sigma_prior_scale = sigma_prior_scale

    def __call__(
        self,
        X: torch.Tensor,
        y: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run the Bayesian linear regression model.

        Args:
            X: Feature matrix of shape ``(N, D)``.
            y: Observed target values of shape ``(N,)``. If ``None``,
               the observation site becomes a sample (useful for prediction).

        Returns:
            Sampled or observed target tensor.
        """
        num_features = X.shape[1]

        # Priors
        weight = pyro.sample(
            "weight",
            dist.Normal(
                torch.zeros(num_features), self.weight_prior_scale * torch.ones(num_features)
            ).to_event(1),
        )
        bias = pyro.sample(
            "bias",
            dist.Normal(torch.tensor(0.0), torch.tensor(self.bias_prior_scale)),
        )
        sigma = pyro.sample(
            "sigma",
            dist.HalfNormal(torch.tensor(self.sigma_prior_scale)),
        )

        # Likelihood
        mean = X @ weight + bias
        pyro.deterministic("mean", mean)

        with pyro.plate("data", X.shape[0]):
            obs = pyro.sample("obs", dist.Normal(mean, sigma), obs=y)

        return obs

    def get_default_config(self) -> Dict[str, Any]:
        return {
            "weight_prior_scale": self.weight_prior_scale,
            "bias_prior_scale": self.bias_prior_scale,
            "sigma_prior_scale": self.sigma_prior_scale,
        }

    def generate_synthetic_data(
        self, num_observations: int, seed: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """Generate synthetic linear regression data.

        Args:
            num_observations: Number of data points.
            seed: Random seed for reproducibility.

        Returns:
            Dictionary with keys ``X``, ``y``, ``true_weights``, ``true_bias``,
            ``true_sigma``.
        """
        if seed is not None:
            torch.manual_seed(seed)

        num_features = 3
        true_weights = torch.tensor([1.0, -2.0, 0.5])
        true_bias = torch.tensor(1.0)
        true_sigma = torch.tensor(0.5)

        X = torch.randn(num_observations, num_features)
        y = X @ true_weights + true_bias + true_sigma * torch.randn(num_observations)

        return {
            "X": X,
            "y": y,
            "true_weights": true_weights,
            "true_bias": true_bias,
            "true_sigma": true_sigma,
        }

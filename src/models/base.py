"""
Base model interface for Pyro MCMC inference.

Provides an abstract base class that standardizes model definition
for use with Pyro's MCMC samplers.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import torch


class BaseModel(ABC):
    """Abstract base class for probabilistic models used with MCMC.

    Subclasses must implement ``__call__`` with Pyro sample statements
    and ``get_default_config`` to provide default hyperparameters.
    """

    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Execute the probabilistic model.

        This method should contain ``pyro.sample`` statements defining
        prior distributions and the likelihood.

        Returns:
            Observed or sampled data tensor.
        """
        raise NotImplementedError

    @abstractmethod
    def get_default_config(self) -> Dict[str, Any]:
        """Return default hyperparameters for the model.

        Returns:
            Dictionary mapping parameter names to default values.
        """
        raise NotImplementedError

    def generate_synthetic_data(
        self, num_observations: int, seed: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """Generate synthetic data for testing.

        Args:
            num_observations: Number of data points to generate.
            seed: Optional random seed for reproducibility.

        Returns:
            Dictionary of data tensors.

        Raises:
            NotImplementedError: If the subclass does not support data generation.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement synthetic data generation."
        )

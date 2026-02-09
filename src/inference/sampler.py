"""
MCMC sampler wrapper.

Provides a high-level interface around Pyro's MCMC class that orchestrates
the full sampling workflow: kernel creation, warmup, sampling, diagnostics,
and posterior predictive generation.
"""

import logging
from typing import Any, Callable, Dict, Optional, Tuple, Union

import torch
import pyro
import pyro.poutine as poutine
from pyro.infer import MCMC, Predictive
from pyro.infer.mcmc import NUTS, HMC

from src.inference.kernels import create_nuts_kernel, create_hmc_kernel

logger = logging.getLogger(__name__)


class MCMCSampler:
    """High-level MCMC sampling interface.

    Wraps Pyro's MCMC engine with a workflow-oriented API covering
    kernel configuration, sampling, diagnostics, and prediction.

    Args:
        model: Pyro model callable.
        kernel_type: ``"NUTS"`` or ``"HMC"``.
        num_samples: Number of posterior samples to collect (after warmup).
        warmup_steps: Number of warmup (adaptation) steps. Defaults to
            ``num_samples`` if not specified.
        num_chains: Number of parallel MCMC chains.
        kernel_kwargs: Additional keyword arguments passed to the kernel
            constructor.

    Example::

        model = BayesianLinearRegression()
        sampler = MCMCSampler(model, num_samples=500, warmup_steps=200)
        sampler.run(X_train, y_train)
        sampler.summary()
        predictions = sampler.predict(model, X_test)
    """

    def __init__(
        self,
        model: Callable,
        kernel_type: str = "NUTS",
        num_samples: int = 1000,
        warmup_steps: Optional[int] = None,
        num_chains: int = 1,
        kernel_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.kernel_type = kernel_type.upper()
        self.num_samples = num_samples
        self.warmup_steps = warmup_steps if warmup_steps is not None else num_samples
        self.num_chains = num_chains
        self.kernel_kwargs = kernel_kwargs or {}

        self._mcmc: Optional[MCMC] = None
        self._posterior_samples: Optional[Dict[str, torch.Tensor]] = None

        # Build the kernel
        self._kernel = self._create_kernel()

    def _create_kernel(self) -> Union[NUTS, HMC]:
        """Instantiate the MCMC kernel based on ``kernel_type``."""
        if self.kernel_type == "NUTS":
            return create_nuts_kernel(self.model, **self.kernel_kwargs)
        elif self.kernel_type == "HMC":
            return create_hmc_kernel(self.model, **self.kernel_kwargs)
        else:
            raise ValueError(
                f"Unknown kernel_type '{self.kernel_type}'. Use 'NUTS' or 'HMC'."
            )

    def run(self, *args: Any, **kwargs: Any) -> None:
        """Execute MCMC sampling.

        Runs warmup adaptation followed by posterior sampling. Pass the same
        data arguments that the model function expects.

        Args:
            *args: Positional arguments forwarded to the model.
            **kwargs: Keyword arguments forwarded to the model.
        """
        logger.info(
            "Starting MCMC: kernel=%s, num_samples=%d, warmup_steps=%d, num_chains=%d",
            self.kernel_type,
            self.num_samples,
            self.warmup_steps,
            self.num_chains,
        )

        self._mcmc = MCMC(
            self._kernel,
            num_samples=self.num_samples,
            warmup_steps=self.warmup_steps,
            num_chains=self.num_chains,
        )
        self._mcmc.run(*args, **kwargs)
        self._posterior_samples = self._mcmc.get_samples()

        logger.info("MCMC sampling completed.")

    def get_samples(self, group_by_chain: bool = False) -> Dict[str, torch.Tensor]:
        """Retrieve posterior samples.

        Args:
            group_by_chain: If ``True``, samples are grouped by chain
                with shape ``(num_chains, num_samples, ...)``.

        Returns:
            Dictionary mapping parameter names to sample tensors.

        Raises:
            RuntimeError: If ``run()`` has not been called.
        """
        if self._mcmc is None:
            raise RuntimeError("No samples available. Call run() first.")
        return self._mcmc.get_samples(group_by_chain=group_by_chain)

    def summary(self, prob: float = 0.9) -> None:
        """Print a summary table of posterior diagnostics.

        Displays mean, standard deviation, median, credibility interval,
        effective sample size, and R-hat for each parameter.

        Args:
            prob: Probability mass for the credibility interval.

        Raises:
            RuntimeError: If ``run()`` has not been called.
        """
        if self._mcmc is None:
            raise RuntimeError("No samples available. Call run() first.")
        self._mcmc.summary(prob=prob)

    def diagnostics(self) -> Dict[str, Any]:
        """Retrieve diagnostic statistics.

        Returns:
            Dictionary containing effective sample size, R-hat,
            and divergent transition counts.

        Raises:
            RuntimeError: If ``run()`` has not been called.
        """
        if self._mcmc is None:
            raise RuntimeError("No samples available. Call run() first.")
        return self._mcmc.diagnostics()

    def predict(
        self,
        model: Callable,
        *args: Any,
        return_sites: Optional[Tuple[str, ...]] = None,
        num_samples: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Generate posterior predictive samples.

        Runs the model forward using each posterior sample to produce
        predictions that capture both parameter uncertainty and
        observation noise.

        Args:
            model: Pyro model callable (can differ from the training model
                if you want to predict on new data).
            *args: Positional arguments forwarded to the model.
            return_sites: Tuple of site names to include in the output.
                Defaults to all sites.
            num_samples: Number of posterior samples to use. Defaults to
                all collected samples.
            **kwargs: Keyword arguments forwarded to the model.

        Returns:
            Dictionary mapping site names to prediction tensors.

        Raises:
            RuntimeError: If ``run()`` has not been called.
        """
        if self._posterior_samples is None:
            raise RuntimeError("No samples available. Call run() first.")

        predictive_kwargs = {
            "model": model,
            "posterior_samples": self._posterior_samples,
        }
        if num_samples is not None:
            predictive_kwargs["num_samples"] = num_samples
        if return_sites is not None:
            predictive_kwargs["return_sites"] = return_sites

        predictive = Predictive(**predictive_kwargs)
        predictions = predictive(*args, **kwargs)

        return predictions

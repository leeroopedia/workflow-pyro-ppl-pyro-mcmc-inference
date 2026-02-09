"""
Convergence diagnostics for MCMC chains.

Provides utilities for evaluating the quality of MCMC samples, including
R-hat convergence checks, effective sample size assessment, and divergent
transition monitoring.
"""

import logging
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)


def check_convergence(
    diagnostics_dict: Dict[str, Any],
    samples: Dict[str, torch.Tensor],
    rhat_threshold: float = 1.05,
    min_ess: float = 100.0,
) -> Dict[str, Any]:
    """Evaluate convergence of MCMC samples.

    Checks R-hat values, effective sample sizes, and counts divergent
    transitions to produce a convergence report.

    Args:
        diagnostics_dict: Output from ``MCMC.diagnostics()``.
        samples: Posterior samples from ``MCMC.get_samples(group_by_chain=True)``.
        rhat_threshold: Maximum acceptable R-hat value. Values above this
            indicate potential non-convergence.
        min_ess: Minimum acceptable effective sample size.

    Returns:
        Dictionary with keys:
            - ``converged`` (bool): Whether all checks pass.
            - ``rhat_issues`` (list): Parameters with R-hat above threshold.
            - ``ess_issues`` (list): Parameters with ESS below minimum.
            - ``num_divergences`` (int): Total divergent transitions.
            - ``details`` (dict): Per-parameter diagnostic values.
    """
    rhat_issues: List[str] = []
    ess_issues: List[str] = []
    details: Dict[str, Dict[str, float]] = {}

    # Extract per-parameter diagnostics if available
    for param_name, param_diag in diagnostics_dict.items():
        if param_name == "divergences":
            continue
        if isinstance(param_diag, dict):
            r_hat = param_diag.get("r_hat")
            n_eff = param_diag.get("n_eff")

            if r_hat is not None:
                r_hat_val = float(r_hat) if torch.is_tensor(r_hat) else float(r_hat)
                if r_hat_val > rhat_threshold:
                    rhat_issues.append(param_name)
                details.setdefault(param_name, {})["r_hat"] = r_hat_val

            if n_eff is not None:
                n_eff_val = float(n_eff) if torch.is_tensor(n_eff) else float(n_eff)
                if n_eff_val < min_ess:
                    ess_issues.append(param_name)
                details.setdefault(param_name, {})["n_eff"] = n_eff_val

    # Count divergent transitions
    num_divergences = 0
    if "divergences" in diagnostics_dict:
        div_data = diagnostics_dict["divergences"]
        if isinstance(div_data, dict):
            for chain_divs in div_data.values():
                if isinstance(chain_divs, (list, tuple)):
                    num_divergences += len(chain_divs)
                elif isinstance(chain_divs, int):
                    num_divergences += chain_divs

    converged = (
        len(rhat_issues) == 0
        and len(ess_issues) == 0
        and num_divergences == 0
    )

    result = {
        "converged": converged,
        "rhat_issues": rhat_issues,
        "ess_issues": ess_issues,
        "num_divergences": num_divergences,
        "details": details,
    }

    if converged:
        logger.info("Convergence check PASSED.")
    else:
        logger.warning(
            "Convergence check FAILED: r_hat issues=%s, ess issues=%s, divergences=%d",
            rhat_issues,
            ess_issues,
            num_divergences,
        )

    return result


def summarize_diagnostics(
    diagnostics_dict: Dict[str, Any],
) -> str:
    """Produce a human-readable summary of MCMC diagnostics.

    Args:
        diagnostics_dict: Output from ``MCMC.diagnostics()``.

    Returns:
        Multi-line string summary.
    """
    lines = ["MCMC Diagnostics Summary", "=" * 40]

    for key, value in diagnostics_dict.items():
        if key == "divergences":
            if isinstance(value, dict):
                total = sum(
                    len(v) if isinstance(v, (list, tuple)) else int(v)
                    for v in value.values()
                )
                lines.append(f"Divergent transitions: {total}")
                for chain_name, divs in value.items():
                    count = len(divs) if isinstance(divs, (list, tuple)) else int(divs)
                    lines.append(f"  {chain_name}: {count}")
        else:
            lines.append(f"{key}: {value}")

    return "\n".join(lines)

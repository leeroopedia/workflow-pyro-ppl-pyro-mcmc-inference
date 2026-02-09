#!/usr/bin/env python3
"""
Run MCMC with detailed convergence diagnostics.

Runs multiple chains and reports convergence statistics including R-hat,
effective sample size, and divergent transition counts.

Usage:
    python scripts/run_diagnostics.py
    python scripts/run_diagnostics.py --num-chains 4 --num-samples 500
    python scripts/run_diagnostics.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
import pyro

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.eight_schools import EightSchools
from src.inference.sampler import MCMCSampler
from src.diagnostics.convergence import check_convergence, summarize_diagnostics
from src.utils.reproducibility import set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--num-chains", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--rhat-threshold", type=float, default=1.05,
        help="R-hat threshold for convergence (default: 1.05)",
    )
    parser.add_argument(
        "--min-ess", type=float, default=100.0,
        help="Minimum effective sample size (default: 100)",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    # Use Eight Schools as a diagnostic benchmark
    model = EightSchools()
    data = model.generate_synthetic_data()

    logger.info("Running MCMC diagnostics with %d chain(s)...", args.num_chains)

    sampler = MCMCSampler(
        model=model,
        kernel_type="NUTS",
        num_samples=args.num_samples,
        warmup_steps=args.warmup_steps,
        num_chains=args.num_chains,
        kernel_kwargs={"target_accept_prob": 0.8},
    )
    sampler.run(data["sigma"], data["y"])

    # Summary table
    logger.info("Posterior Summary (90%% credibility interval):")
    sampler.summary(prob=0.9)

    # Detailed diagnostics
    diag = sampler.diagnostics()
    samples = sampler.get_samples()

    convergence_report = check_convergence(
        diag, samples, rhat_threshold=args.rhat_threshold, min_ess=args.min_ess
    )

    logger.info("\nConvergence Report:")
    logger.info("  Converged: %s", convergence_report["converged"])
    logger.info("  R-hat issues: %s", convergence_report["rhat_issues"])
    logger.info("  ESS issues: %s", convergence_report["ess_issues"])
    logger.info("  Divergences: %d", convergence_report["num_divergences"])

    diag_text = summarize_diagnostics(diag)
    logger.info("\n%s", diag_text)

    logger.info("Diagnostics completed.")


if __name__ == "__main__":
    main()

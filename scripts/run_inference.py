#!/usr/bin/env python3
"""
Run MCMC inference using Pyro's NUTS or HMC sampler.

Usage:
    python scripts/run_inference.py
    python scripts/run_inference.py --config config/default.yaml
    python scripts/run_inference.py --model eight_schools --num-samples 500
    python scripts/run_inference.py --kernel HMC --warmup-steps 200
    python scripts/run_inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
import pyro

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.linear_regression import BayesianLinearRegression
from src.models.eight_schools import EightSchools
from src.inference.sampler import MCMCSampler
from src.diagnostics.convergence import check_convergence, summarize_diagnostics
from src.utils.reproducibility import set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_model(args):
    """Construct the probabilistic model based on arguments."""
    if args.model == "linear_regression":
        return BayesianLinearRegression(
            weight_prior_scale=args.weight_prior_scale,
            bias_prior_scale=args.bias_prior_scale,
            sigma_prior_scale=args.sigma_prior_scale,
        )
    elif args.model == "eight_schools":
        return EightSchools()
    else:
        raise ValueError(f"Unknown model: {args.model}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model
    parser.add_argument(
        "--model",
        type=str,
        default="linear_regression",
        choices=["linear_regression", "eight_schools"],
        help="Model to run inference on (default: linear_regression)",
    )

    # Kernel
    parser.add_argument(
        "--kernel",
        type=str,
        default="NUTS",
        choices=["NUTS", "HMC"],
        help="MCMC kernel type (default: NUTS)",
    )

    # Sampler
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1000,
        help="Number of posterior samples (default: 1000)",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=500,
        help="Number of warmup steps (default: 500)",
    )
    parser.add_argument(
        "--num-chains",
        type=int,
        default=1,
        help="Number of parallel MCMC chains (default: 1)",
    )

    # Kernel options
    parser.add_argument(
        "--target-accept-prob",
        type=float,
        default=0.8,
        help="Target acceptance probability (default: 0.8)",
    )
    parser.add_argument(
        "--max-tree-depth",
        type=int,
        default=10,
        help="Maximum NUTS tree depth (default: 10)",
    )
    parser.add_argument(
        "--jit", action="store_true", default=False, help="Enable JIT compilation"
    )

    # Model hyperparameters
    parser.add_argument("--weight-prior-scale", type=float, default=10.0)
    parser.add_argument("--bias-prior-scale", type=float, default=10.0)
    parser.add_argument("--sigma-prior-scale", type=float, default=5.0)

    # Data
    parser.add_argument(
        "--num-observations",
        type=int,
        default=200,
        help="Number of synthetic observations (default: 200)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    # Config file (optional override)
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (overrides command-line defaults)",
    )

    args = parser.parse_args()

    # Load config file if provided
    if args.config:
        from src.utils.config import load_config

        config = load_config(args.config)
        # Apply config values as defaults (CLI args take precedence)
        if "seed" in config:
            args.seed = config["seed"]
        if "kernel" in config:
            kc = config["kernel"]
            if "type" in kc:
                args.kernel = kc["type"]
            if "target_accept_prob" in kc:
                args.target_accept_prob = kc["target_accept_prob"]
            if "max_tree_depth" in kc:
                args.max_tree_depth = kc["max_tree_depth"]
            if "jit_compile" in kc:
                args.jit = kc["jit_compile"]
        if "sampler" in config:
            sc = config["sampler"]
            if "num_samples" in sc:
                args.num_samples = sc["num_samples"]
            if "warmup_steps" in sc:
                args.warmup_steps = sc["warmup_steps"]
            if "num_chains" in sc:
                args.num_chains = sc["num_chains"]

    # Set seed
    set_seed(args.seed)

    # Build model
    logger.info("Building model: %s", args.model)
    model = build_model(args)

    # Generate data
    logger.info("Generating synthetic data...")
    if args.model == "linear_regression":
        data = model.generate_synthetic_data(args.num_observations, seed=args.seed)
        X, y = data["X"], data["y"]
        logger.info(
            "Data: %d observations, %d features", X.shape[0], X.shape[1]
        )
        logger.info("True weights: %s", data["true_weights"])
        logger.info("True bias: %.2f", data["true_bias"].item())
        logger.info("True sigma: %.2f", data["true_sigma"].item())
        model_args = (X, y)
    else:
        data = model.generate_synthetic_data()
        model_args = (data["sigma"], data["y"])
        logger.info("Using Eight Schools dataset (%d schools)", data["y"].shape[0])

    # Configure kernel kwargs
    kernel_kwargs = {
        "target_accept_prob": args.target_accept_prob,
        "max_tree_depth": args.max_tree_depth,
        "jit_compile": args.jit,
    }

    # Run MCMC
    sampler = MCMCSampler(
        model=model,
        kernel_type=args.kernel,
        num_samples=args.num_samples,
        warmup_steps=args.warmup_steps,
        num_chains=args.num_chains,
        kernel_kwargs=kernel_kwargs,
    )
    sampler.run(*model_args)

    # Print summary
    logger.info("Posterior Summary:")
    sampler.summary(prob=0.9)

    # Check convergence
    diag = sampler.diagnostics()
    diag_summary = summarize_diagnostics(diag)
    logger.info("\n%s", diag_summary)

    # Posterior predictive
    logger.info("Generating posterior predictive samples...")
    if args.model == "linear_regression":
        predictions = sampler.predict(
            model, X, None, return_sites=("obs", "mean", "weight", "bias", "sigma")
        )
        pred_mean = predictions["obs"].mean(dim=0)
        logger.info("Posterior predictive mean shape: %s", pred_mean.shape)
        logger.info(
            "Mean absolute error: %.4f", (pred_mean - y).abs().mean().item()
        )
    else:
        predictions = sampler.predict(
            model, data["sigma"], None, return_sites=("obs", "theta", "mu", "tau")
        )
        pred_mean = predictions["obs"].float().mean(dim=0)
        logger.info("Posterior predictive mean: %s", pred_mean)

    logger.info("Inference completed successfully.")


if __name__ == "__main__":
    main()

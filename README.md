# Pyro MCMC Inference

> Bayesian posterior sampling using Pyro's MCMC framework with NUTS and HMC kernels, including diagnostics and posterior predictive generation.

## Overview

### What is this?

This repository implements a complete workflow for Markov Chain Monte Carlo (MCMC) inference using [Pyro](https://pyro.ai/), a probabilistic programming library built on PyTorch. It provides model definitions, sampling configuration, convergence diagnostics, and posterior predictive utilities — everything needed to go from a probabilistic model to calibrated posterior estimates.

### Why use this?

Variational inference is fast but produces approximate posteriors. When you need **exact posterior samples** — for reliable uncertainty quantification, multimodal posteriors, or model comparison — MCMC is the right tool. This workflow wraps Pyro's NUTS/HMC samplers with a clean interface that handles the full pipeline: model definition, kernel configuration, warmup adaptation, sampling, convergence checking, and prediction.

### When to use this?

Use this workflow when:

- Posterior accuracy matters more than speed (scientific inference, medical statistics)
- The posterior may be multimodal or have complex geometry
- You need calibrated uncertainty estimates (credibility intervals, posterior predictive checks)
- Your dataset is small to moderate (hundreds to low thousands of observations)

**Example use cases:**

- Estimating treatment effects in a hierarchical experiment (Eight Schools)
- Bayesian regression with full posterior over coefficients
- Model comparison using posterior predictive density
- Inference on custom probabilistic models defined with Pyro primitives

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- CPU is sufficient; GPU optional

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-pyro-ppl-pyro-mcmc-inference.git
cd workflow-pyro-ppl-pyro-mcmc-inference
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run Bayesian linear regression with NUTS (default)
python scripts/run_inference.py

# Run the Eight Schools hierarchical model
python scripts/run_inference.py --model eight_schools --num-samples 1000

# Use HMC instead of NUTS
python scripts/run_inference.py --kernel HMC --warmup-steps 300

# Run with a config file
python scripts/run_inference.py --config config/default.yaml
```

---

## Project Structure

```
workflow-pyro-ppl-pyro-mcmc-inference/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters and sampler settings
├── src/
│   ├── __init__.py
│   ├── models/                    # Probabilistic model definitions
│   │   ├── __init__.py
│   │   ├── base.py                # Abstract base class for models
│   │   ├── linear_regression.py   # Bayesian linear regression
│   │   └── eight_schools.py       # Eight Schools hierarchical model
│   ├── inference/                 # MCMC sampling engine
│   │   ├── __init__.py
│   │   ├── kernels.py             # NUTS and HMC kernel factories
│   │   └── sampler.py             # High-level MCMCSampler wrapper
│   ├── diagnostics/               # Convergence and quality checks
│   │   ├── __init__.py
│   │   └── convergence.py         # R-hat, ESS, divergence checking
│   └── utils/                     # Configuration and reproducibility
│       ├── __init__.py
│       ├── config.py              # YAML config loading
│       └── reproducibility.py     # Seed management
├── scripts/                       # Entry points
│   ├── run_inference.py           # Main inference script
│   └── run_diagnostics.py         # Detailed convergence diagnostics
├── examples/                      # Standalone worked examples
│   ├── bayesian_linear_regression.py
│   ├── eight_schools.py
│   └── condition_with_poutine.py
└── tests/                         # Unit tests
    ├── __init__.py
    ├── test_models.py
    └── test_inference.py
```

**Why this structure?** MCMC inference workflows have distinct concerns — model specification, kernel/sampler configuration, convergence assessment, and prediction — that benefit from separation. The `src/models/` directory holds reusable model definitions; `src/inference/` handles kernel creation and sampling orchestration; `src/diagnostics/` provides convergence checks that are independent of any particular model. Scripts in `scripts/` are thin entry points, while `examples/` contains self-contained demonstrations that use Pyro directly.

---

## Configuration

All settings can be controlled via command-line flags or a YAML config file.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `kernel.type` | Sampling kernel: `NUTS` or `HMC` | `NUTS` |
| `kernel.target_accept_prob` | Target acceptance rate (higher = more robust, slower) | `0.8` |
| `kernel.max_tree_depth` | Max NUTS tree depth (limits leapfrog steps to 2^depth) | `10` |
| `sampler.num_samples` | Number of posterior samples after warmup | `1000` |
| `sampler.warmup_steps` | Adaptation steps (step size + mass matrix tuning) | `500` |
| `sampler.num_chains` | Number of parallel MCMC chains | `1` |
| `diagnostics.rhat_threshold` | R-hat convergence threshold | `1.05` |
| `diagnostics.min_ess` | Minimum effective sample size | `100` |

---

## Detailed Usage

### Step-by-Step Guide

The MCMC inference workflow follows 7 steps:

**1. Define the probabilistic model** — Write a Python function using `pyro.sample` for random variables, `pyro.plate` for conditional independence, and `pyro.deterministic` for derived quantities.

**2. Condition on observed data** — Either pass `obs=` to `pyro.sample` directly, or use `pyro.poutine.condition` for external conditioning.

**3. Select the MCMC kernel** — Choose `NUTS` (automatic trajectory length, recommended) or `HMC` (manual trajectory configuration).

**4. Configure the sampler** — Set `num_samples`, `warmup_steps`, and `num_chains`.

**5. Run the sampler** — Call `mcmc.run()` with model arguments. Warmup adapts step size and mass matrix; sampling collects posterior draws.

**6. Check diagnostics** — Inspect R-hat (< 1.05), effective sample size (> 100), and divergent transitions (should be 0).

**7. Generate posterior predictive** — Use `Predictive` with `posterior_samples` to propagate uncertainty into predictions.

### Using the High-Level API

```python
from src.models.linear_regression import BayesianLinearRegression
from src.inference.sampler import MCMCSampler

model = BayesianLinearRegression()
data = model.generate_synthetic_data(200, seed=42)

sampler = MCMCSampler(model, kernel_type="NUTS", num_samples=500, warmup_steps=300)
sampler.run(data["X"], data["y"])

sampler.summary()
predictions = sampler.predict(model, data["X"], None)
```

### Using Pyro Directly

```python
import pyro
import pyro.distributions as dist
from pyro.infer import MCMC, NUTS, Predictive

def model(X, y=None):
    weight = pyro.sample("weight", dist.Normal(0., 10.).expand([3]).to_event(1))
    sigma = pyro.sample("sigma", dist.HalfNormal(5.))
    with pyro.plate("data", X.shape[0]):
        pyro.sample("obs", dist.Normal(X @ weight, sigma), obs=y)

nuts = NUTS(model, target_accept_prob=0.8)
mcmc = MCMC(nuts, num_samples=1000, warmup_steps=500)
mcmc.run(X_train, y_train)
mcmc.summary()

predictive = Predictive(model, mcmc.get_samples())
preds = predictive(X_test, None)
```

### Advanced Options

- **Multiple chains** for R-hat diagnostics: `--num-chains 4`
- **JIT compilation** for speed: `--jit`
- **Custom target acceptance**: `--target-accept-prob 0.9` (more robust for difficult posteriors)
- **External conditioning**: See `examples/condition_with_poutine.py`

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Adding a New Model

1. Create a new file in `src/models/` inheriting from `BaseModel`
2. Implement `__call__` with `pyro.sample` statements
3. Implement `get_default_config()` returning default hyperparameters
4. Optionally implement `generate_synthetic_data()` for testing
5. Register the model in `scripts/run_inference.py`

---

## References

- [Pyro Documentation](https://docs.pyro.ai/)
- [Pyro MCMC Tutorial](https://pyro.ai/examples/bayesian_regression.html)
- [Pyro Source Repository](https://github.com/pyro-ppl/pyro)
- Hoffman & Gelman (2014), "The No-U-Turn Sampler", [arXiv:1111.4246](https://arxiv.org/abs/1111.4246)
- Neal (2012), "MCMC using Hamiltonian Dynamics", [arXiv:1206.1901](https://arxiv.org/pdf/1206.1901.pdf)
- Rubin (1981), "Estimation in Parallel Randomized Experiments", Journal of Educational Statistics

---

## License

Apache 2.0

"""Tests for probabilistic model definitions."""

import torch
import pyro
import pyro.poutine as poutine

from src.models.linear_regression import BayesianLinearRegression
from src.models.eight_schools import EightSchools


def test_linear_regression_trace():
    """Verify the linear regression model produces expected sample sites."""
    pyro.clear_param_store()
    model = BayesianLinearRegression()
    X = torch.randn(10, 3)
    y = torch.randn(10)

    trace = poutine.trace(model).get_trace(X, y)
    assert "weight" in trace.nodes
    assert "bias" in trace.nodes
    assert "sigma" in trace.nodes
    assert "obs" in trace.nodes
    assert "mean" in trace.nodes


def test_linear_regression_synthetic_data():
    """Verify synthetic data generation produces correct shapes."""
    model = BayesianLinearRegression()
    data = model.generate_synthetic_data(50, seed=0)
    assert data["X"].shape == (50, 3)
    assert data["y"].shape == (50,)
    assert data["true_weights"].shape == (3,)


def test_eight_schools_trace():
    """Verify the Eight Schools model produces expected sample sites."""
    pyro.clear_param_store()
    model = EightSchools()
    data = model.generate_synthetic_data()

    trace = poutine.trace(model).get_trace(data["sigma"], data["y"])
    assert "mu" in trace.nodes
    assert "tau" in trace.nodes
    assert "eta" in trace.nodes
    assert "theta" in trace.nodes
    assert "obs" in trace.nodes


def test_eight_schools_default_data():
    """Verify the default Eight Schools dataset."""
    model = EightSchools()
    data = model.generate_synthetic_data()
    assert data["y"].shape == (8,)
    assert data["sigma"].shape == (8,)

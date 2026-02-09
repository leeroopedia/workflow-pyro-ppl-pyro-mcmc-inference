"""Model definitions for MCMC inference."""

from src.models.base import BaseModel
from src.models.linear_regression import BayesianLinearRegression
from src.models.eight_schools import EightSchools

__all__ = ["BaseModel", "BayesianLinearRegression", "EightSchools"]

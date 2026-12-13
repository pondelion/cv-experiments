"""Explicit training and prediction entry points."""

from .inference import predict
from .trainer import train

__all__ = ["predict", "train"]

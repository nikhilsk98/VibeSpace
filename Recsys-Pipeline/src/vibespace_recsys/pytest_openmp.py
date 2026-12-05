"""Pytest plugin (``-p vibespace_recsys.pytest_openmp``): on macOS make PyTorch and LightGBM share one
OpenMP runtime before either is imported (see :mod:`vibespace_model.runtime`)."""

from vibespace_model.runtime import ensure_single_openmp

ensure_single_openmp()

"""Typed errors of the recsys pipeline (the CLI maps them to exit codes)."""

from __future__ import annotations


class RecsysError(Exception):
    """Base class of every recsys pipeline error."""


class ConfigError(RecsysError):
    """The configuration is missing or invalid."""


class DataError(RecsysError):
    """Input data is missing, inconsistent or fails a check (exit code 3)."""


class LeakageError(DataError):
    """An interaction or timestamp crosses the train / validation / test boundary."""


class GateError(RecsysError):
    """A model failed a quality or bias gate (exit code 4)."""

# encoding: utf-8

"""Initialization module for crunch-cube package."""

from importlib.metadata import PackageNotFoundError, version

try:
    # The version is derived from the git tag at build time (setuptools-scm).
    __version__ = version("cr_cube")
except PackageNotFoundError:  # pragma: no cover - source tree that was never installed
    __version__ = "0+unknown"

#!/usr/bin/env python
# coding: utf-8

import os

from setuptools import setup


def ascii_bytes_from(path, *paths):
    """
    Return the ASCII characters in the file specified by *path* and *paths*.
    The file path is determined by concatenating *path* and any members of
    *paths* with a directory separator in between.
    """
    file_path = os.path.join(path, *paths)
    with open(file_path) as f:
        ascii_bytes = f.read()
    return ascii_bytes


# read required text from files
thisdir = os.path.dirname(__file__)
readme = ascii_bytes_from(thisdir, "README.md")

# The version is not declared here: setuptools-scm derives it from the git tag
# (see [tool.setuptools_scm] in pyproject.toml). Users can check the installed
# version with `python -c 'from cr.cube import __version__; print(__version__)'`

install_requires = ["scipy", "tabulate"]

test_requires = ["pytest", "pytest-cov", "mock", "coverage"]

setup(
    name="cr_cube",
    description="Crunch.io Cube library",
    long_description=readme,
    long_description_content_type="text/markdown",
    url="https://github.com/Crunch-io/crunch-cube/",
    project_urls={
        "Changelog": "https://github.com/Crunch-io/crunch-cube/releases",
    },
    classifiers=[
        "Programming Language :: Python",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    author="Crunch.io",
    author_email="dev@crunch.io",
    license="MIT License",
    install_requires=install_requires,
    extras_require={"testing": test_requires},
    package_dir={"": "src"},
    include_package_data=True,
    entry_points={},
    zip_safe=True,
)

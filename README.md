# crunch-cube

![Build Status](https://github.com/Crunch-io/crunch-cube/workflows/CI/badge.svg)
![Coverage Status](https://codecov.io/gh/Crunch-io/crunch-cube/branch/master/graph/badge.svg?token=C6auKOj8tZ)
![Documentation Status](https://readthedocs.org/projects/crunch-cube/badge/?version=latest)

---

`cr.cube` is an open source Python library that turns Crunch cube JSON responses
into table-like numpy results.

## Introduction

A _cube_ is the JSON response the [Crunch.io](https://crunch.io) platform returns
for an analysis query. It contains many internal details that an end user does
not need. This library handles them and gives you the relevant data, mostly as
`numpy` arrays, including:

- cross-tabulations of one or more variables
- margins and bases
- proportions and percentages
- statistics such as scale means, z-scores and p-values

## Installation

    pip install cr-cube

CI tests Python 3.9 to 3.12.

## Usage

Get the cube JSON from Crunch (for example with pycrunch, rcrunch or scrunch),
load it into a `dict`, and pass it to `Cube`:

    >>> from cr.cube.cube import Cube

    >>> cube = Cube(cube_response)
    >>> cube
    Cube(name='v4', dimension_types='CAT x CAT')

A cube has one or more _partitions_, which hold the results you would show as a
table. A two-dimensional cube like this one has a single slice:

    >>> slice_ = cube.partitions[0]
    >>> slice_.row_labels
    array(['B', 'C'], dtype='<U1')
    >>> slice_.column_labels
    array(['C', 'E'], dtype='<U1')
    >>> slice_.counts
    array([[5., 2.],
           [5., 3.]])
    >>> slice_.column_proportions
    array([[0.5, 0.4],
           [0.5, 0.6]])
    >>> slice_.rows_margin
    array([7., 8.])

Use `CubeSet` for analyses that are made of more than one cube response.

## API documentation

See <https://crunch-cube.readthedocs.io/en/latest> for the API reference.

## Development

Install from a local checkout, inside a virtual environment:

    pip install -e '.[testing]'

Run the tests from the repository root:

    pytest

Coverage must stay at 100%:

    pytest --cov=src --cov-report=term-missing

CI also checks formatting, linting and types. To run the same checks:

    pip install tox
    tox -e formatter
    tox -e lint
    tox -e typechecker

### Code graph (optional)

The repository is set up to use graphify, a knowledge
graph of the code that helps you and coding agents find your way around it.

    uv tool install graphifyy

If `graphify-out/graph.json` does not exist, run `/graphify .` in Claude Code to
build it. Then ask it questions, or refresh it after changing code:

    graphify query "how does a cube become a slice?"
    graphify update .

## Contributing

Pull requests target `master`. Release notes are generated from merged pull
requests, so please:

- give your PR a title that reads well as a changelog line, for example
  `Fix pruning of empty numeric-array x MR vectors`;
- add **one label** to your PR: `bug`, `enhancement`, `documentation`,
  `maintenance`, `breaking-change`, or `skip-changelog` (to leave it out of the
  notes). Unlabelled PRs end up under "Other changes".

See [RELEASING.md](https://github.com/Crunch-io/crunch-cube/blob/master/RELEASING.md)
for how releases are made.

## Changes

Release notes for every version are published on
[GitHub Releases](https://github.com/Crunch-io/crunch-cube/releases).
Changes up to version 3.3.12 are in
[HISTORY.md](https://github.com/Crunch-io/crunch-cube/blob/master/HISTORY.md).

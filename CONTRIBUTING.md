# Contributing to shapcub

All commands run from the root of a clone of https://github.com/gon-uri/shapcub.

## Development install

```bash
git clone https://github.com/gon-uri/shapcub
cd shapcub
python -m venv .venv
.venv/bin/python -m pip install -e ".[all,test,notebooks]"
```

`[all]` adds pandas, matplotlib, shap and shapiq (shapiq needs Python 3.12 or later; without it the
shapiq tests are skipped). The only required dependency is numpy.

## Tests

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q tests             # fast suite
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q tests --runslow   # also the slow, exhaustive checks
```

The suite also runs the code blocks of `README.md` (`tests/test_readme.py`,
`tests/test_readme_pycon.py`), checks that the links and images of `README.md` and `docs/` resolve,
that the notebooks ran without error, and that the documentation, notebooks and examples contain no
absolute path, e-mail address or user name (`tests/test_docs.py`).

Only numpy, pytest and scikit-learn are needed (`pip install -e ".[test]"`). A test that needs an
optional package (pandas, matplotlib, shap, shapiq, IPython, nbclient) is skipped with a reason that
names it (`-rs` lists them); so is a test that reads a file that the sdist does not
hold (`docs/`, `notebooks/`, `examples/`) or a data file that is not part of this repository. Figures in tests are drawn with the fallback
font DejaVu Sans, shipped with matplotlib (`tests/conftest.py`), so layouts are the same on every
machine. Notebook 03 and `examples/adult_census.py` read Adult census from the cache of
`shapiq_benchmark` and never download it: without that cache their test is skipped with a message
saying so.

Continuous integration (`.github/workflows/tests.yml`, GitHub Actions) runs the matrix below on
ubuntu-latest and macos-latest, plus a build of the sdist and wheel (metadata check, contents check,
wheel installed in a fresh environment, README quick start).

### Testing matrix

Clean installs with uv, each in a fresh virtual environment, project installed from the working tree,
`OMP_NUM_THREADS=1 python -m pytest -q tests -rs`, macOS (arm64). Every combination below passed with
no failure; skipped tests name what they need (an optional package, or `--runslow`).

| Python | Install | Resolved |
|---|---|---|
| 3.11, 3.12, 3.14 | `.[test]` | numpy 2.4.6 (3.11) or 2.5.4, scikit-learn 1.9.1, pytest 9.2.0 |
| 3.11, 3.12, 3.14 | `.[test,pandas,plot]` | + pandas 3.1.1, matplotlib 3.11.2 |
| 3.12 | `.[all,test,notebooks]` + pyarrow, `--runslow` | + shap 0.54.1, shapiq 1.8.0, nbclient 0.11.0, pyarrow 26.0.1 |
| 3.11 | lowest versions (`--resolution lowest-direct`) | numpy 1.25.0, pandas 2.1.0, matplotlib 3.11.0, scikit-learn 1.4.0, shap 0.47.0, pytest 7.0.0 |
| 3.12 | lowest versions (`--resolution lowest-direct`) | numpy 1.26.0, pandas 2.1.1, matplotlib 3.11.0, scikit-learn 1.4.0, shap 0.47.0, pytest 7.0.0 |

The lower bounds of `pyproject.toml` are those of the lowest-version rows (the `to_shap` plots need
shap 0.47). Python 3.10 is not supported: matplotlib 3.11, needed for the figures (`hatchcolor`),
requires Python 3.11.

## The example script

`.venv/bin/python examples/adult_census.py` writes the example figures and
`examples/adult_census/output.txt`.

## Rules the code and the documentation follow

- **Every number in the documentation comes from executed output.** A number in `README.md`,
  `docs/` or a notebook is copied from the output of code that was run (for the README:
  `examples/adult_census/output.txt`); never edit a number by hand.
- **Wording rule.** No string the library emits may state or imply that a result is exact, verified
  or reliable outside the allowed guarantee phrases ("exact for every model", "exact if interaction
  order <= k", ...). It is enforced by `shapcub._common.wording_violations` in the tests.
- **Visual style.** All figures follow one style, implemented in `shapcub/style.py` and
  `shapcub/notes.py`.
- The code of the rule modules `shapcub/rules.py`, `designs.py`, `theory.py`, `games.py` and
  `shapiq_compat.py` is that of version 0.1.0; the paper's experiments ran on a frozen copy of
  them, kept with the experiment code in the companion repository
  [arrayshap-paper](https://github.com/gon-uri/arrayshap-paper).


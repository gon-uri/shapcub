"""The ```pycon blocks of the README run as written, on a small synthetic frame that
stands in for Adult census (names model, X_train, X_test).

Since the practitioner-first rewrite the blocks live in "## Quick start" (one prediction, one data
set) and "## Explaining a model, step by step"; the practitioner part of the README spans from
"## Quick start" to "## Learn more" and contains the sections "Is it for my problem?" and "Install"."""
from __future__ import annotations

import pathlib
import re
import warnings

import numpy as np
import pytest

README = pathlib.Path(__file__).resolve().parents[1] / "README.md"


def _section() -> str:
    text = README.read_text(encoding="utf-8")
    start = text.index("## Quick start")
    end = text.index("\n## Learn more", start)
    return text[start:end]


def _statements(block: str) -> list[str]:
    """Statements of a pycon block: '>>> ' lines with their '... ' continuations; outputs are ignored."""
    out: list[str] = []
    for line in block.splitlines():
        if line.startswith(">>> "):
            out.append(line[4:])
        elif line.startswith("... ") or line == "...":
            out[-1] += "\n" + line[4:]
    return out


def _blocks() -> list[str]:
    return re.findall(r"```pycon\n(.*?)```", _section(), flags=re.S)


def test_section_shape():
    sec = _section()
    blocks = _blocks()
    assert len(blocks) == 5 and len(sec.splitlines()) <= 200
    assert _statements(blocks[0]) == ["import shapcub",
                                      "expl = shapcub.explain(model, X_test.iloc[0], X_train)",
                                      "expl.plot()"]
    assert _statements(blocks[1]) == ['ex = shapcub.Explainer(model, X_train, output="margin")',
                                      "es = ex(X_test)", "es.plot()"]
    assert "](examples/adult_census/global_summary.png)" in sec
    assert "](examples/adult_census/local_composite.png)" in sec
    if (README.parent / "examples").is_dir():                  # the repository (the sdist has no examples/)
        assert (README.parent / "examples" / "adult_census" / "local_composite.png").exists()
    assert "```python" not in sec                         # tests/test_readme.py keeps its four blocks
    for phrase in ("all 32 benchmark settings", "54 of 58 settings", "10% relative error",
                   "This does not prove the values exact", "noisy=True"):
        assert phrase in " ".join(sec.split()), phrase


def test_pycon_blocks_run(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    pytest.importorskip("sklearn")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(0)
    N = 400
    X = pd.DataFrame({
        "age": rng.integers(18, 80, N).astype(np.int64),
        "hours per week": rng.integers(10, 70, N).astype(np.int64),
        "capital gain": np.where(rng.random(N) < 0.1, rng.integers(1000, 20000, N), 0).astype(np.int64),
        "sex": pd.Categorical(rng.choice(["Female", "Male"], N)),
        "relationship": pd.Categorical(rng.choice(["Husband", "Wife", "Own-child", "Unmarried"], N)),
        "education (years)": rng.integers(1, 17, N).astype(np.int64),
    })
    y = ((X["age"] > 40) & (X["education (years)"] > 10)) | (X["capital gain"] > 5000)
    model = HistGradientBoostingClassifier(max_depth=3, max_iter=30, categorical_features="from_dtype",
                                           random_state=0).fit(X, np.where(y, ">50K", "<=50K"))
    ns = {"model": model, "X_train": X.iloc[:300], "X_test": X.iloc[300:360].reset_index(drop=True)}
    monkeypatch.chdir(tmp_path)                           # checkpoint and save write here
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                   # notes and verdict warnings are expected
        for block in _blocks():
            for stmt in _statements(block):
                code = compile(stmt, "README.md", "single" if "\n" not in stmt else "exec")
                exec(code, ns)                            # noqa: S102
                plt.close("all")
    import shapcub
    assert isinstance(ns["expl"], shapcub.Explanation)
    assert isinstance(ns["es"], shapcub.ExplanationSet) and len(ns["es"]) == 60
    assert (tmp_path / "runs" / "adult" / "manifest.json").exists()
    assert (tmp_path / "adult_300.npz").exists()


def test_readme_claims_are_scoped():
    """The threshold paragraph does not promise a flag (a hard cut on a sum of 16 Gaussian
    features, averaged over 100 reference rows, got 'warning' and not 'unreliable'); the benchmark
    claim names its scope; the extras that the section needs are named."""
    sec = " ".join(_section().split())
    assert 'Such rows are flagged "unreliable"' not in sec
    assert "they can miss it" in sec
    assert "best of 13 sampling and regression estimators at its own budget" in sec
    assert "best in most" not in sec.lower()
    text = README.read_text(encoding="utf-8")
    start = text.index("## Install")
    install = text[start:text.index("\n## ", start + 1)]
    assert '".[pandas,plot]"' in install and '".[all]"' in install
    assert "shapiq_benchmark" in sec and "savefig" in sec


def test_threshold_model_is_warned_not_silent():
    """The README says the checks usually warn on a hard cut on a sum of features: they must at least warn."""
    import shapcub
    rng = np.random.default_rng(1)
    bg, X = rng.normal(size=(100, 16)), rng.normal(size=(4, 16))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = shapcub.Explainer(lambda Z: (Z.sum(1) > 0).astype(float), bg)(X, progress=False)
    assert all(e.verdict.status in ("warning", "fallback") for e in es)

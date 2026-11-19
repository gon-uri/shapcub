"""The code blocks of README.md must run as written and print what the README says."""
import contextlib
import io
import pathlib
import re
import warnings

import numpy as np
import pytest

README = pathlib.Path(__file__).resolve().parents[1] / "README.md"
RULES = README.parent / "docs" / "rules.md"          # the table of rules


def _python_blocks():
    text = README.read_text(encoding="utf-8")
    return re.findall(r"```python\n(.*?)```", text, flags=re.S)


def _run(block):
    namespace = {"__name__": "readme_block"}
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("error")          # the examples must not trigger warnings
        exec(compile(block, str(README), "exec"), namespace)  # noqa: S102
    return namespace, out.getvalue()


def test_readme_has_the_expected_blocks():
    blocks = _python_blocks()
    assert len(blocks) == 4
    for block in blocks:                         # every block is self-contained
        assert "import" in block.splitlines()[0] or "from" in block.splitlines()[0]


def test_block_1_model_example():
    pytest.importorskip("sklearn")
    ns, out = _run(_python_blocks()[0])
    res = ns["res"]
    assert res.n_evaluations == 340 and "340" in out
    assert abs(res.efficiency_gap) < 1e-9
    assert np.abs(res.values - ns["exact"]).max() < 1e-9


def test_block_2_diagnostics():
    ns, out = _run(_python_blocks()[1])
    lines = out.strip().splitlines()
    assert abs(float(lines[0])) > 1e-2                           # efficiency gap far from 0
    assert lines[-4].startswith("0.0 [0.0, 0.0, 0.0]")           # threshold game: level gaps blind
    assert float(lines[-3]) == pytest.approx(-1.0)               # ... efficiency gap is -1
    assert abs(float(lines[-2])) < 1e-12                         # +-1 pair: efficiency gap 0
    assert float(lines[-1]) > 0.1                                # ... level gaps flag it
    res, game = ns["res"], ns["game"]
    assert np.allclose(np.abs(res.values - game.shapley_values()), 1 / 12)


def test_block_3_theory():
    from fractions import Fraction as F

    block = _python_blocks()[2]
    ns, _ = _run(block)
    theory = ns["theory"]
    # the values quoted in the comments of the block
    assert theory.lower_bound(n=30, t=4) == 872
    assert theory.n_evaluations("hermite", 30, a=2, b=2) == 932
    assert theory.n_evaluations("hybrid", 30) == 2978
    assert theory.error_constant(2, 2, k=10) == F(-7, 20)
    assert theory.birkhoff_weights(theory.HYBRID_CONDITIONS) == (F(7, 30), F(1, 60), F(8, 15), F(7, 30), F(-1, 60))
    for quoted in ("872", "932", "2978", "Fraction(-7, 20)"):
        assert quoted in block


def test_block_4_shapiq():
    pytest.importorskip("shapiq")
    ns, _ = _run(_python_blocks()[3])
    assert ns["iv"].estimation_budget == 528 == ns["approx"].required_budget()
    assert ns["approx"].last_result_.rule == "hybrid"


@pytest.mark.skipif(not RULES.exists(), reason="needs docs/rules.md of the repository (not in the sdist)")
def test_numbers_quoted_in_the_rules_table():
    import shapcub as sc
    from shapcub import theory

    text = RULES.read_text(encoding="utf-8")
    assert "288 / 2 108 / 32 970" in text and "528 / 2 978 / 43 070" in text
    assert [theory.n_evaluations("simpson_oa", n) for n in (16, 30, 101)] == [288, 2108, 32970]
    assert [theory.n_evaluations("hybrid", n) for n in (16, 30, 101)] == [528, 2978, 43070]
    assert [theory.n_evaluations("hybrid", n, seed=0) for n in (16, 30, 101)] == [528, 2978, 43070]
    assert "538\u2013544 / 1 984 / 26 112" in text and "528 / 1 968 / 26 096" in text
    assert [theory.n_evaluations("ffd_rd", n) for n in (16, 30, 101)] == [528, 1968, 26096]
    assert [theory.n_evaluations("hermite", n, a=3, b=2) for n in (16, 30, 101)] == [834, 4992, 176954]
    assert [theory.lower_bound(n, 4) for n in (16, 30, 101)] == [242, 872, 10102]
    assert "n = 7, 8, 10, 17, 19, 33, 65, 129, 257" in README.read_text(encoding="utf-8")  # Limitations
    rows = [sc.designs.oa_strength5_rows(n) for n in range(5, 259)]
    jumps = [n for n, (before, after) in zip(range(6, 259), zip(rows, rows[1:])) if after != before]
    assert jumps == [7, 8, 10, 17, 19, 33, 65, 129, 257]

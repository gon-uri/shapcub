"""Tests of shapcub.planning.

Sampling designs and the tree-model test belong to other modules; these tests
replace them with small stand-ins (design = D(1,1) ∪ all prefixes of k
antithetic pairs) so that only the planning logic is under test.
"""
from __future__ import annotations

import re
import sys
import types
from math import comb

import numpy as np
import pytest

import shapcub
from shapcub import planning, theory
from shapcub._common import (G_ALL, G_ORDER, BudgetError, guarantee_for, parse_bytes, result_bytes,
                             wording_violations)
from shapcub._types import Plan

SESSION2 = """\
shapcub plan · 14 features · background of 20 rows
  method        end-layer rule H(2,1)
  why           budget 150 is below 212 (H(2,2)) but covers H(2,1) (121), exact if interaction
                order <= 3
  cost          121 coalitions × 20 background rows = 2,420 predictions (no model call yet)
  exact when    no group of 4 or more features interacts (for example tree models of depth
                <= 3 on their raw output or margin); otherwise approximate, with no error bound
  also gives    each feature's effect alone and in full context, the pair values with all other
                features absent (exact for every model); checks that can only warn
  alternatives  all coalitions: 16,384 (327,680 predictions); exact for every model
                hybrid rule: 466 (9,320 predictions); exact when no group of 5 or more interacts
                sampling: from 74 (1,480 predictions); random estimate with a standard error
  terms         coalition = the instance with some features replaced by background values;
                details and the full option table: plan.details()"""

SESSION4_LINES = """\
  data set      1,000 rows × 466 coalitions × 100 background rows = 46,600,000 predictions
                in 33 model calls (14,545 coalitions per call within max_memory=256MB)
  results       2.1 MB (pair tables of every row kept as float32)"""

LOWER_BOUND_14 = ("lower bound 184 coalitions: no method that sees the model only through coalition values "
                  "is exact for every model of order <= 4 with fewer; the bound is not known to be attained")

TREE_NOTE = ("This looks like a tree ensemble: tree-specific algorithms (for example shap.TreeExplainer "
             "with feature_perturbation=\"interventional\") are the better choice.")
CLASSIFIER_NOTE = ("Probabilities add interactions of every order through the link function; "
                   "output=\"log_odds\" is often within the class.")


# ------------------------------------------------------------------ stand-ins for other modules
def _stub_design(n: int, k: int, seed: int | None) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0 if seed is None else seed)
    perms = []
    for _ in range(k):
        p = rng.permutation(n)
        perms += [p, p[::-1]]
    perms = np.array(perms)
    rows = [np.zeros(n, bool), np.ones(n, bool)]
    for i in range(n):
        e = np.zeros(n, bool)
        e[i] = True
        rows += [e, ~e]
    for p in perms:
        s = np.zeros(n, bool)
        for j in p:
            s = s.copy()
            s[j] = True
            rows.append(s)
    return np.unique(np.array(rows), axis=0), perms


def _stub_pairs(n: int, budget: int, seed: int | None) -> int:
    if len(_stub_design(n, 2, seed)[0]) > budget:
        raise BudgetError(f"budget {budget} is below sampling's minimum")
    k = 2
    while k + 1 <= budget // 2 and len(_stub_design(n, k + 1, seed)[0]) <= budget:
        k += 1
    return k


def _stub_search(n: int, budget: int, seed: int | None) -> tuple[int, int]:
    try:
        k = _stub_pairs(n, budget, seed)
    except BudgetError:
        return 0, 0
    return k, len(_stub_design(n, k, seed)[0])


def _stub_budget_for_pairs(n: int, k: int, seed: int | None) -> int | None:
    b = max(len(_stub_design(n, k, seed)[0]), 2 * k)
    return b if _stub_search(n, b, seed)[0] >= k else None


def _stub_budget_for_se(n: int, seed: int | None) -> int:
    return max(len(_stub_design(n, 10, seed)[0]), 20)


def _default_budget(n: int) -> int:
    """Default sampling budget: the cost of H(2,2), raised to reach 30 pairs."""
    from shapcub.planning import cost
    b = _stub_budget_for_pairs(n, 30, None) or _stub_budget_for_se(n, None)
    return max(int(cost("hermite", n, 2, 2)), b)


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch):
    sampling = types.ModuleType("shapcub.sampling")
    sampling.antithetic_design = _stub_design
    sampling.n_pairs_for_budget = _stub_pairs
    sampling._search = _stub_search
    sampling._budget_for_se = _stub_budget_for_se
    sampling._budget_for_pairs = _stub_budget_for_pairs
    sampling._MIN_SE_PAIRS = 10
    sampling._DEFAULT_PAIRS = 30
    masking = types.ModuleType("shapcub.masking")
    masking.is_tree_model = lambda model: bool(getattr(model, "is_tree", False))
    for name, mod in (("sampling", sampling), ("masking", masking)):
        monkeypatch.setitem(sys.modules, f"shapcub.{name}", mod)
        monkeypatch.setattr(shapcub, name, mod, raising=False)


def _collapse(s: str) -> str:
    return " ".join(s.split())


def _fields(text: str) -> dict[str, str]:
    """Plan text -> {label: value with whitespace collapsed}; the header under key ''."""
    out: dict[str, list[str]] = {"": [text.splitlines()[0]]}
    label = ""
    for line in text.splitlines()[1:]:
        m = re.match(r"^  (\S.{0,13}?)\s{2,}(\S.*)$", line)
        if m and not line.startswith(" " * 16):
            label = m.group(1).strip()
            out[label] = [m.group(2)]
        else:
            out[label].append(line.strip())
    return {k: _collapse(" ".join(v)) for k, v in out.items()}


# ------------------------------------------------------------------ plan previews
def test_session2_fields_verbatim():
    plan = planning.choose(14, background_rows=20, budget=150)
    text = str(plan)
    assert text.splitlines()[0] == SESSION2.splitlines()[0]
    assert _fields(text) == _fields(SESSION2)
    labels = [ln[2:16].strip() for ln in text.splitlines()[1:] if not ln.startswith(" " * 16)]
    assert labels == ["method", "why", "cost", "exact when", "also gives", "alternatives", "terms"]
    assert all(len(ln) <= 92 for ln in text.splitlines())
    assert (plan.method, plan.params, plan.n_evaluations, plan.row) == ("hermite(2,1)", {"a": 2, "b": 1}, 121, "R11")
    assert plan.n_predictions == 2420 and plan.guarantee == guarantee_for("hermite(2,1)", {"a": 2, "b": 1})
    assert plan.lower_bound_order4 == 184


def test_session2_alternative_calls():
    p = planning.choose(14, background_rows=20)
    assert (p.method, p.row, p.n_evaluations) == ("enumeration", "R6", 16384)
    assert p.reason == ("all 2^14 = 16,384 coalitions cost 327,680 predictions, within "
                        "max_predictions=1,000,000: exact for every model")
    assert _fields(str(p))["method"] == "all coalitions"
    p = planning.choose(14, background_rows=20, budget=300)
    assert (p.method, p.row) == ("hermite(2,2)", "R10")
    assert p.reason == "budget 300 is below the hybrid's 466 but covers H(2,2) (212), exact if interaction order <= 4"
    p = planning.choose(14, background_rows=20, budget=100)
    assert (p.method, p.row) == ("permutation", "R12")
    k = _stub_pairs(14, 100, None)
    assert p.params == {"n_pairs": k, "seed": None}
    assert p.n_evaluations == len(_stub_design(14, k, None)[0]) <= 100
    assert p.reason == ("budget 100 is below 121, the cost of the cheapest rule beyond order 2; antithetic "
                        "permutation sampling had lower median error than H(1,1) in 11 of 12 black-box "
                        "benchmark settings")
    p = planning.choose(14, background_rows=20, budget=150, assume_order=3)
    assert (p.method, p.row) == ("hermite(2,1)", "R7")
    assert p.reason == ("assume_order=3: H(2,1) is the cheapest shipped rule that is exact for every model "
                        "of interaction order <= 3")


def test_details_adds_table_lower_bound_and_scope():
    plan = planning.choose(14, background_rows=20, budget=150)
    d = plan.details()
    assert d.startswith(str(plan) + "\n")
    assert LOWER_BOUND_14 in _collapse(d)
    assert "benchmark scope" in d and "32 settings" in d
    table = d[len(str(plan)):]
    for name, m in (("H(1,1)", 30), ("H(2,1)", 121), ("H(2,2)", 212), ("hybrid", 466), ("sampling", 74),
                    ("all 2^14", 16384)):
        line = next(ln for ln in table.splitlines() if ln[2:].startswith(name + " "))
        assert f"{m:,}" in line and f"{m * 20:,}" in line
    assert next(ln for ln in table.splitlines() if ln[2:].startswith("H(2,1)")).startswith("* ")
    assert sum(ln.startswith("* ") for ln in table.splitlines()) == 1
    assert all(len(ln) <= 92 for ln in d.splitlines())


# ------------------------------------------------------------------ decision table rows
def test_r1_one_feature():
    p = planning.choose(1, background_rows=5, method="hybrid")
    assert (p.method, p.row, p.n_evaluations, p.reason) == ("trivial", "R1", 2, "one feature: its value is the whole difference")
    assert p.guarantee.label == G_ALL
    assert str(p).splitlines()[0] == "shapcub plan · 1 feature · background of 5 rows"


def test_r2_requested_method_is_never_replaced():
    p = planning.choose(14, method="H(1,1)", budget=10_000, goal="exact", noisy=True)
    assert (p.method, p.params, p.row, p.n_evaluations) == ("hermite(1,1)", {"a": 1, "b": 1}, "R2", 30)
    p = planning.choose(14, method="hybrid", seed=0)
    assert (p.method, p.params, p.n_evaluations) == ("hybrid", {"seed": 0}, 466)
    p = planning.choose(14, method="enumeration")
    assert p.n_evaluations == 2 ** 14 and p.guarantee.label == G_ALL
    with pytest.raises(BudgetError, match="budget 200 is too small: H\\(2,2\\) needs 212 coalitions for 14 "
                                          "features; pass budget >= 212, or omit budget to let shapcub choose"):
        planning.choose(14, method="hermite(2,2)", budget=200)
    with pytest.raises(ValueError, match="n <= 20"):
        planning.choose(21, method="enumeration")
    with pytest.raises(ValueError, match="n > 512"):
        planning.choose(513, method="hybrid")
    p = planning.choose(14, method="permutation")
    k = _stub_pairs(14, _default_budget(14), None)
    assert k >= 30
    assert (p.method, p.params["n_pairs"]) == ("permutation", k)
    assert p.guarantee == guarantee_for("permutation", {})


def test_r3_goal_exact():
    p = planning.choose(12, background_rows=100, goal="exact")
    assert (p.method, p.row) == ("enumeration", "R3")
    assert p.reason == 'goal="exact": all 2^12 = 4,096 coalitions; exact for every model'
    with pytest.raises(BudgetError):
        planning.choose(12, goal="exact", budget=4095)
    with pytest.raises(ValueError, match="n <= 20"):
        planning.choose(21, goal="exact")


def test_r4_noisy():
    p = planning.choose(14, background_rows=20, noisy=True)
    assert (p.method, p.row) == ("permutation", "R4")
    assert p.params["n_pairs"] == _stub_pairs(14, _default_budget(14), None) >= 30
    assert p.reason.startswith("noisy=True: the checks of the rules assume a deterministic output")
    p = planning.choose(8, noisy=True, budget=256)
    assert (p.method, p.row) == ("enumeration", "R4")


def test_r5_budget_error_text():
    with pytest.raises(BudgetError) as err:
        planning.choose(14, budget=29)
    # plain words, ending with what to do (was "below 30, the cost of the cheapest method
    # (H(1,1)) for n = 14; sampling needs at least 74")
    assert str(err.value) == ("budget 29 is too small: every method needs at least 30 coalitions for 14 features; "
                              "pass budget >= 30, or omit budget to let shapcub choose")
    assert len(str(err.value)) <= 3 * 92
    assert isinstance(err.value, ValueError)


def test_r6_variants():
    p = planning.choose(10, background_rows=100, budget=1024)
    assert (p.method, p.row) == ("enumeration", "R6")
    assert p.reason == "budget 1,024 covers all 2^10 = 1,024 coalitions: exact for every model"
    p = planning.choose(13, background_rows=100)  # 819,200 predictions <= 10^6
    assert (p.method, p.row) == ("enumeration", "R6")
    p = planning.choose(14, background_rows=100)  # 1,638,400 > 10^6 and 16,384 > 466
    assert (p.method, p.row) == ("hybrid", "R9")
    p = planning.choose(14, background_rows=100, max_predictions=2_000_000)
    assert p.method == "enumeration"
    p = planning.choose(5, background_rows=100_000)  # 3.2e6 predictions, but 2^5 <= hybrid's 32
    assert (p.method, p.row) == ("enumeration", "R6")
    assert p.reason == "all 2^5 = 32 coalitions cost no more than hybrid rule (32): exact for every model"
    p = planning.choose(21, background_rows=1)
    assert p.method == "hybrid"  # n > 20 never enumerates by default


def test_r7_assume_order():
    p = planning.choose(14, background_rows=100, assume_order=2)
    assert (p.method, p.row) == ("hermite(1,1)", "R7")
    p = planning.choose(14, background_rows=100, assume_order=4)
    assert (p.method, p.row, p.n_evaluations) == ("hermite(2,2)", "R7", 212)
    p = planning.choose(14, background_rows=100, assume_order=4, budget=150)  # too small: continue at R10
    assert (p.method, p.row) == ("hermite(2,1)", "R11")
    assert any(n.startswith("assume_order=4: H(2,2) needs 212 coalitions") for n in p.notes)
    p = planning.choose(9, background_rows=2000, assume_order=5)  # H(3,2) 176 < min(200, 512)
    assert (p.method, p.params, p.n_evaluations, p.row) == ("hermite(3,2)", {"a": 3, "b": 2}, 176, "R7")
    assert p.guarantee.label == G_ORDER(5)
    p = planning.choose(30, background_rows=100, assume_order=5)  # H(3,2) 4,992 >= hybrid 2,978
    assert (p.method, p.row) == ("hybrid", "R9")
    assert any(n.startswith("assume_order=5: H(3,2) needs 4,992 coalitions") for n in p.notes)
    p = planning.choose(10, background_rows=2000, assume_order=10)
    assert (p.method, p.row) == ("enumeration", "R7")


def test_r8_rough():
    p = planning.choose(30, background_rows=100, goal="rough")
    assert (p.method, p.row) == ("permutation", "R8")
    assert p.params["n_pairs"] == _stub_pairs(30, comb(30, 2) + 62, None)
    assert p.reason.endswith("Not a guarantee of 10%.")
    p = planning.choose(30, goal="rough", budget=500, seed=3)
    assert p.params == {"n_pairs": _stub_pairs(30, 500, 3), "seed": 3}
    assert p.n_evaluations == len(_stub_design(30, p.params["n_pairs"], 3)[0])


def test_r9_hybrid_reasons_and_notes():
    p = planning.choose(30, background_rows=100, seed=0)
    assert (p.method, p.params, p.n_evaluations) == ("hybrid", {"seed": 0}, theory.n_evaluations("hybrid", 30, seed=0))
    assert p.reason.startswith("no budget given: the hybrid is exact if no group of 5 or more features interacts")
    assert "no benchmark at this number of features" not in p.notes
    p = planning.choose(30, budget=3000)
    assert p.reason.startswith("budget 3,000 covers it: ")
    assert "no benchmark at this number of features" in planning.choose(31).notes
    assert "no benchmark at this number of features" in planning.choose(17, background_rows=100).notes
    assert "no benchmark at this number of features" not in planning.choose(16, background_rows=100).notes


@pytest.mark.parametrize("n", [19, 24, 65, 70])
def test_wasteful_n_note(n):
    p = planning.choose(n, background_rows=100)
    assert p.method == "hybrid"
    chy, c22 = p.n_evaluations, n * n + n + 2
    from shapcub import designs
    expected = (f"At n = {n} the library's strength-5 array has {designs.oa_strength5_rows(n):,} rows, so the "
                f"hybrid costs {chy:,} coalitions, {chy / theory.lower_bound(n, 4):.1f} times the lower bound "
                f"for order 4. H(2,2) ({c22:,}) has the same exactness class.")
    assert expected in p.notes


@pytest.mark.parametrize("n", [18, 25, 64, 71])
def test_no_wasteful_note(n):
    p = planning.choose(n, background_rows=100)
    assert p.method == "hybrid"
    assert not any(note.startswith("At n =") for note in p.notes)


def test_r10_to_r13_by_budget():
    n = 30
    c11, c21, c22 = 2 * n + 2, comb(n, 2) + 2 * n + 2, n * n + n + 2
    p = planning.choose(n, budget=c22)
    assert (p.method, p.row, p.n_evaluations) == ("hermite(2,2)", "R10", c22)
    p = planning.choose(n, budget=c22 - 1)
    assert (p.method, p.row, p.n_evaluations) == ("hermite(2,1)", "R11", c21)
    assert p.reason == f"budget {c22 - 1:,} is below {c22:,} (H(2,2)) but covers H(2,1) ({c21:,}), exact if interaction order <= 3"
    p = planning.choose(n, budget=6 * n - 10)
    assert (p.method, p.row) == ("permutation", "R12")
    assert p.n_evaluations <= 6 * n - 10
    p = planning.choose(n, budget=6 * n - 11)
    assert (p.method, p.row, p.n_evaluations) == ("hermite(1,1)", "R13", c11)
    assert p.reason == f"budget {6 * n - 11} allows only H(1,1) ({c11}), exact if interaction order <= 2"


def test_beyond_512_features():
    p = planning.choose(513)
    assert (p.method, p.row, p.n_evaluations) == ("hermite(2,2)", "R10", 513 * 513 + 513 + 2)
    assert "No strength-5 array ships for n > 512; H(2,2) is used." in p.notes
    assert next(o for o in p.options if o.name == "hybrid").n_evaluations is None
    assert wording_violations(str(p)) == [] and wording_violations(p.details()) == []


# ------------------------------------------------------------------ costs and data sets
def test_cost_counts():
    for n in (3, 6, 14, 40):
        assert planning.cost("hermite", n, 2, 1) == theory.hermite_count(n, 2, 1)
        assert planning.cost("hermite(2,2)", n) == theory.hermite_count(n, 2, 2)
        assert planning.cost("hybrid", n, seed=1) == theory.n_evaluations("hybrid", n, seed=1)
        assert planning.cost("enumeration", n) == 2 ** n
        assert planning.cost("permutation", n) == 6 * n - 10
    assert planning.cost("trivial", 1) == 2
    assert planning.cost("hybrid", 14) == 466 and planning.cost("hybrid", 14, seed=0) == 466
    with pytest.raises(ValueError):
        planning.cost("nonsense", 5)


def test_cost_matches_brute_force_designs():
    from shapcub import designs
    for n in (5, 7, 10):
        for a, b in ((1, 1), (2, 1), (1, 2), (2, 2), (3, 2)):
            sizes = np.array([bin(s).count("1") for s in range(2 ** n)])
            assert planning.cost("hermite", n, a, b) == int(((sizes <= a) | (sizes >= n - b)).sum())
        A = designs.assign_columns(n, None, 2)
        ends = designs.end_layers(n, 2, 2)
        assert planning.cost("hybrid", n, seed=2) == len(np.unique(np.vstack([A, ends]), axis=0))


def test_data_set_cost_session4():
    calls, k, nbytes, tier = planning.data_set_cost(466, 14, 100, 1000, 176, "256MB", "512MB", True)
    assert (calls, k, nbytes, tier) == (33, 14545, 2_115_096, "full")
    calls, k, _, _ = planning.data_set_cost(466, 14, 100, 1000, None, "256MB", "512MB", True)
    assert calls is None and k is None
    assert planning.data_set_cost(466, 14, 100, 1000, 10 ** 9, "256MB", "512MB", True)[:2] == (466_000, 1)
    # tiers forced by small limits
    P = 91
    assert planning.data_set_cost(466, 14, 100, 1000, 176, "256MB", 12 * 1000 * P - 1, True)[3] == "index"
    assert planning.data_set_cost(466, 14, 100, 1000, 176, "256MB", 4 * 1000 * P - 1, True)[3] == "sums"
    _, _, nb, tier = planning.data_set_cost(466, 14, 100, 1000, 176, "256MB", "512MB", False, has_split=False)
    assert tier == "none" and nb == result_bytes(14, 1000, "none", has_split=False, has_se=False) == 1000 * (44 * 14 + 178)


def test_session4_plan_lines():
    p = planning.choose(14, background_rows=100, n_rows=1000, bytes_per_row=176, output_kind="log_odds")
    assert (p.n_model_calls, p.coalitions_per_call, p.result_bytes, p.pair_storage) == (33, 14545, 2_115_096, "full")
    assert SESSION4_LINES in str(p)
    assert not any(note.startswith("explaining") for note in p.notes)
    assert p.n_predictions == 46_600  # per row; the data-set line holds the total
    p = planning.choose(14, background_rows=100, n_rows=1000, bytes_per_row=176, max_memory=2 ** 28)
    assert "within max_memory=268435456)" in _collapse(str(p))
    p = planning.choose(14, background_rows=100, n_rows=1000)
    assert _fields(str(p))["data set"] == "1,000 rows × 466 coalitions × 100 background rows = 46,600,000 predictions"
    assert p.n_model_calls is None


def test_result_tiers_in_plan():
    p = planning.choose(14, background_rows=100, n_rows=1000, bytes_per_row=176, max_result_memory="1MB")
    assert p.pair_storage == "index"
    assert "pair indices of every row kept as float32; pair ends as sums over rows" in _collapse(str(p))
    p = planning.choose(14, background_rows=100, n_rows=1000, bytes_per_row=176, max_result_memory="100KB")
    assert p.pair_storage == "sums" and "pair sums over rows only (max_result_memory)" in _collapse(str(p))
    p = planning.choose(14, background_rows=100, n_rows=1000, bytes_per_row=176, has_pairs=False)
    assert p.pair_storage == "none" and "no pair tables (method)" in _collapse(str(p))
    assert "pair values" not in _fields(str(p))["also gives"]
    p = planning.choose(14, background_rows=100, n_rows=1000, bytes_per_row=176, budget=150)  # H(2,1): no index
    assert p.pair_storage == "none"
    assert p.result_bytes == result_bytes(14, 1000, "none", has_split=True, has_se=False)
    p = planning.choose(14, background_rows=100, n_rows=1000, bytes_per_row=176, budget=100)  # permutation
    assert p.result_bytes == result_bytes(14, 1000, "none", has_split=False, has_se=True)


def test_large_total_note():
    p = planning.choose(100, background_rows=100, n_rows=1000, bytes_per_row=800)
    total = 1000 * p.n_evaluations * 100
    assert total == 4_286_800_000
    note = (f"explaining 1,000 rows costs {total:,} predictions; cost is proportional to the background rows "
            f"(max_background) and to the coalitions (budget=)")
    assert p.notes[0] == note


def test_notes_order():
    class Tree:
        is_tree = True
    pre = ("background subsampled from 32,561 to 100 rows (max_background)",)
    p = planning.choose(17, background_rows=100, n_rows=10_000, bytes_per_row=176, model=Tree(),
                        output_kind="probability", notes=pre)
    assert p.notes[0] == pre[0]
    assert p.notes[1].startswith("explaining 10,000 rows costs")
    assert p.notes[2:] == ("no benchmark at this number of features", TREE_NOTE, CLASSIFIER_NOTE)
    assert planning.choose(14, background_rows=100, model=object()).notes == ()
    assert CLASSIFIER_NOTE not in planning.choose(10, output_kind="probability").notes  # enumeration
    assert CLASSIFIER_NOTE in planning.choose(14, budget=150, output_kind="probability").notes


def test_r7_note_after_wasteful_note_and_before_benchmark_note():
    """Note order (wasteful n; n > 512; R7 note; no benchmark)."""
    p = planning.choose(20, background_rows=20, assume_order=7)  # H(4,3) 7,547 >= the hybrid's cost
    assert p.method == "hybrid" and len(p.notes) == 3
    assert p.notes[0].startswith("At n = 20 the library's strength-5 array")
    assert p.notes[1].startswith("assume_order=7: H(4,3) needs 7,547 coalitions")
    assert p.notes[2] == "no benchmark at this number of features"
    p = planning.choose(600, assume_order=4, budget=5000)  # H(2,2) does not fit: continue at R10 or below
    assert p.notes[0].startswith("assume_order=4: H(2,2) needs")
    p = planning.choose(600, assume_order=5, budget=600 ** 2 + 600 + 2)  # H(3,2) does not fit; R10
    assert p.method == "hermite(2,2)" and p.row == "R10"
    assert p.notes[0] == "No strength-5 array ships for n > 512; H(2,2) is used."
    assert p.notes[1].startswith("assume_order=5: H(3,2) needs")


def test_groups_header():
    p = planning.choose(5, background_rows=20, n_columns=9, budget=20)
    assert str(p).splitlines()[0] == "shapcub plan · 5 players (9 columns) · background of 20 rows"
    p = planning.choose(5, background_rows=1, n_columns=5)
    assert str(p).splitlines()[0] == "shapcub plan · 5 features · background of 1 row"
    assert "× 1 background row =" in str(p)


# ------------------------------------------------------------------ inputs, wording, round trip
def test_input_errors():
    with pytest.raises(TypeError):
        planning.choose(14, budget=150.0)
    with pytest.raises(TypeError):
        planning.choose(14, budget=True)
    with pytest.raises(ValueError):
        planning.choose(14, goal="fast")
    with pytest.raises(ValueError):
        planning.choose(14, assume_order=0)
    with pytest.raises(ValueError, match="unknown method"):
        planning.choose(14, method="hybird")
    with pytest.raises(ValueError):
        planning.choose(0)
    assert planning.choose(14, budget=np.int64(150)).method == "hermite(2,1)"
    assert planning.choose(14, method="AUTO", budget=150).row == "R11"


def _grid():
    yield planning.choose(1)
    for n in (2, 3, 4, 6, 14, 30):
        for kw in ({}, {"background_rows": 100}, {"goal": "exact"}, {"goal": "rough"}, {"noisy": True},
                   {"assume_order": 3}, {"assume_order": 6}, {"method": "H(1,2)"}, {"method": "H(3,1)"},
                   {"method": "permutation"}, {"output_kind": "probability", "background_rows": 100},
                   {"n_rows": 500, "bytes_per_row": 64, "background_rows": 50}):
            if n > 20 and kw.get("goal") == "exact":
                continue
            yield planning.choose(n, **kw)
        for budget in (2 * n + 2, 6 * n - 10, comb(n, 2) + 2 * n + 2, n * n + n + 2, 3000):
            try:
                yield planning.choose(n, budget=budget, n_rows=200, bytes_per_row=100, background_rows=10)
            except BudgetError:
                assert n <= 4  # sampling's minimum exceeds the cheapest rule only at tiny n
    yield planning.choose(19, background_rows=100, n_rows=10 ** 4, bytes_per_row=100)


def test_wording_rule_on_every_plan_string():
    seen = set()
    for p in _grid():
        seen.add(p.row)
        for s in (str(p), p.details(), p.reason, *p.notes, p.guarantee.words,
                  *(o.guarantee_short for o in p.options)):
            assert wording_violations(s) == [], (p.row, s)
        assert all(len(ln) <= 92 for ln in str(p).splitlines())
        assert all(len(ln) <= 92 for ln in p.details().splitlines())
    assert {"R1", "R2", "R3", "R4", "R6", "R7", "R8", "R9", "R10", "R11", "R12", "R13"} <= seen


def test_plan_round_trip_and_types():
    for p in (planning.choose(14, background_rows=20, budget=150),
              planning.choose(14, background_rows=100, n_rows=1000, bytes_per_row=176),
              planning.choose(14, budget=100)):
        assert isinstance(p, Plan)
        assert Plan.from_dict(p.to_dict()) == p
        assert all(isinstance(getattr(p, f), int) for f in ("n", "background_rows", "n_evaluations", "n_predictions"))


def test_alternatives_per_method():
    alts = _fields(str(planning.choose(14, background_rows=100)))["alternatives"]
    assert alts.startswith("all coalitions: 16,384 (1,638,400 predictions)")
    assert "end-layer rule H(1,1): 30 (3,000 predictions)" in alts and "hybrid rule" not in alts
    alts = _fields(str(planning.choose(14, background_rows=20, budget=100)))["alternatives"]
    assert "sampling" not in alts and "hybrid rule: 466" in alts
    alts = _fields(str(planning.choose(30, budget=200)))["alternatives"]
    assert "all coalitions" not in alts
    assert "alternatives" not in _fields(str(planning.choose(1)))


def test_parse_bytes_used_for_max_memory():
    p1 = planning.choose(14, background_rows=100, n_rows=1000, bytes_per_row=176, max_memory="256MB")
    p2 = planning.choose(14, background_rows=100, n_rows=1000, bytes_per_row=176, max_memory=parse_bytes("256MB"))
    assert p1.coalitions_per_call == p2.coalitions_per_call == 14545


# ------------------------------------------------------------------ too few pairs
def test_sampling_with_fewer_than_ten_pairs_carries_a_note():
    """The plan did not say that 2 pairs cannot estimate the sampling error."""
    for kw in ({"budget": 100}, {"method": "permutation", "budget": 100}, {"noisy": True, "budget": 100},
               {"goal": "rough", "budget": 100}):
        p = planning.choose(14, **kw)
        assert p.method == "permutation"
        k = p.params["n_pairs"]
        assert k < 10
        note = (f"only {k} sample pairs: the sampling error cannot be estimated; a budget of at least "
                f"{_stub_budget_for_se(14, None):,} gives 10 pairs")
        assert note in p.notes, p.notes
        assert p.guarantee == guarantee_for("permutation", {})        # the guarantee words do not change
        assert not wording_violations(note)
        assert _collapse(note) in _collapse(str(p))
        assert "too few pairs to estimate its standard error" in _collapse(str(p))
        assert "an estimated standard error" not in _collapse(str(p))
    p = planning.choose(14, method="permutation", budget=5000)
    assert p.params["n_pairs"] >= 10 and not any("sample pairs" in s for s in p.notes)
    assert "with an estimated standard error" in _collapse(str(p))


def test_r6_override_of_rough_and_assume_order_is_noted():
    """goal="rough" and assume_order=k were silently overridden by R6 when all coalitions fit."""
    for kw, start in (({"goal": "rough"}, 'goal="rough" not used'), ({"assume_order": 2}, "assume_order=2 not used")):
        p = planning.choose(10, background_rows=100, **kw)
        assert p.method == "enumeration"
        assert any(nt.startswith(start) and "pass budget= below 1,024" in nt for nt in p.notes), p.notes
        assert not wording_violations(" ".join(p.notes))
    assert not any("not used" in nt for nt in planning.choose(10, background_rows=100).notes)
    # with a budget below 2^n the option is used, and no note
    p = planning.choose(14, background_rows=20, assume_order=3, budget=150)
    assert p.method == "hermite(2,1)" and not any("not used" in nt for nt in p.notes)


def test_plan_and_verdict_show_their_text_when_a_cell_ends_with_them():
    """A notebook cell ending with `plan` shows the plan's text, not the dataclass field dump."""
    pretty = pytest.importorskip("IPython.lib.pretty").pretty
    p = planning.choose(14, background_rows=20, budget=150)
    assert pretty(p) == str(p) and pretty(p).startswith("shapcub plan · 14 features")
    assert repr(p).startswith("Plan(")          # repr stays the dataclass form for debugging


def test_r6_on_a_data_set_notes_the_cost_against_the_hybrid():
    """Lowering max_background from 100 to 50 switches 14 features to all coalitions, 35 times the
    hybrid's predictions for 200 rows; a note says so. The method stays per row."""
    p = planning.choose(14, background_rows=50, n_rows=200)
    assert p.method == "enumeration"
    note = next(nt for nt in p.notes if nt.startswith("all coalitions cost 35 times the hybrid rule here"))
    assert "(163,840,000 against 4,660,000 predictions for 200 rows)" in note and 'method="hybrid"' in note
    assert not wording_violations(note)
    assert not any("times the hybrid" in nt for nt in planning.choose(14, background_rows=50).notes)   # one row
    assert not any("times the hybrid" in nt for nt in planning.choose(10, background_rows=100, n_rows=200).notes)

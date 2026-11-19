"""The modules chained by hand without api.py.

The chain follows the data flow: Masker -> planning.choose -> probe_design -> evaluate_rows ->
run_rule / compute / statistics / run -> build_explanation -> SetBuilder -> reductions, texts, plots,
persist. Every number is compared with brute force on the model itself.
"""
from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import itertools
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shapcub import diagnostics as D
from shapcub import evaluation, planning
from shapcub import explanation as X
from shapcub import interactions as I
from shapcub._common import G_ALL, output_words, wording_violations
from shapcub._types import VerdictContext

ROOT = Path(__file__).resolve().parents[1]
N_ROWS = 8


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def case():
    pd = pytest.importorskip("pandas")
    sk = pytest.importorskip("sklearn.ensemble")
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder
    rng = np.random.default_rng(0)
    NN = 200
    df = pd.DataFrame({
        "age": rng.integers(18, 80, NN).astype(np.int64),
        "income": rng.normal(50, 15, NN).astype(np.float32),
        "colour": pd.Categorical(rng.choice(["red", "green", "blue"], NN)),
        "flag": rng.random(NN) > 0.5,
        "score": rng.normal(0, 1, NN),
    })
    df["twin"] = df["score"] * 2.0 + 1.0                        # perfectly dependent: I5 must fire
    y = ((df.age > 45) & (df.income > 50)) | ((df.colour == "red") & df.flag) | (df.score > 1)
    pre = ColumnTransformer([("oh", OneHotEncoder(), ["colour"])], remainder="passthrough")
    model = make_pipeline(pre, sk.GradientBoostingClassifier(n_estimators=15, max_depth=3, random_state=0))
    model.fit(df, y)
    return df, model


def _chain(df, model, method):
    from shapcub import masking
    Xr, bg = df.iloc[:N_ROWS], df.iloc[100:115]
    masker = masking.Masker(model, Xr, bg, seed=0)
    names, n = masker.feature_names, masker.n
    plan = planning.choose(n, background_rows=masker.background_rows, method=method, seed=0, model=model,
                           output_kind=masker.output_kind, n_columns=len(masker.columns), n_rows=N_ROWS,
                           bytes_per_row=masker.bytes_per_row)
    dep = D.dependence_note(masker.background_numeric, masker.background_numeric_names)
    design = evaluation.probe_design(lambda g: I.run_rule(plan, g), plan.n)
    expls, rows, ctx, ow = [], [], None, None
    for row, store in evaluation.evaluate_rows(masker, design, range(N_ROWS)):
        if ctx is None:
            ctx = VerdictContext(plan=plan, feature_names=tuple(names), output_kind=masker.output_kind,
                                 output_dtype=str(masker.output_dtype), background_rows=masker.background_rows,
                                 assume_order=None, dependence=dep)
            ow = output_words(masker.output_kind, masker.output_name, masker.target_label, masker.units)
        result = I.run_rule(plan, store.replay(0))
        q = I.compute(store, plan, result, 0)
        stats = D.statistics(q, result, plan)
        floors = evaluation.roundoff_floors(store, plan, 0)
        verdict, rec = D.run(q, result, stats, floors=floors, grand_spread=store.grand_spread,
                             max_abs_raw=float(store.max_abs_raw[0]), context=ctx)
        data, codes = masker.row_data([row])
        e = X.build_explanation(
            plan=plan, store=store, result=result, q=q, verdict=verdict, record=rec, floors=floors, column=0,
            names=names, feature_values=masker.feature_values, display_values=masker.display_values,
            groups=masker.groups, output_name=masker.output_name, output_kind=masker.output_kind,
            output_words=ow, model_name=masker.model_name,
            reference=f"average over {masker.background_rows} background rows", adjust=True,
            provenance={"background_sha1": masker.background_sha1})
        expls.append(e)
        rows.append((data[0], codes[0]))
    return masker, plan, ctx, ow, dep, expls, rows


def _table(df, model, masker, r):
    """v(S) for every S by direct masking of the frame (brute force)."""
    Xr, bg = df.iloc[:N_ROWS], df.iloc[100:115]
    names, n = masker.feature_names, masker.n
    t = np.zeros(2 ** n)
    for S in itertools.product([0, 1], repeat=n):
        Z = bg.copy()
        for j, c in enumerate(names):
            if S[j]:
                Z[c] = Z[c].where(np.zeros(len(Z), dtype=bool), Xr.iloc[r][c])
        t[sum(b << j for j, b in enumerate(S))] = model.predict_proba(Z)[:, 1].mean()
    return t


# ------------------------------------------------------------------ seams
def test_dependence_note_takes_numeric_column_names(case):
    """I5 needs the names of the numeric background columns, which differ
    from the player names whenever a column is non-numeric."""
    from shapcub import masking
    df, model = case
    m = masking.Masker(model, df.iloc[:3], df.iloc[100:130], seed=0)
    assert m.background_numeric_names == ["age", "income", "score", "twin"]
    assert m.background_numeric.shape == (30, 4)
    chk = D.dependence_note(m.background_numeric, m.background_numeric_names)
    assert chk is not None and chk.fired and "score and twin" in chk.sentence
    with pytest.raises(ValueError):
        D.dependence_note(m.background_numeric, m.feature_names)


@pytest.mark.parametrize("method", ["hybrid", "auto"])
def test_chain_local_against_brute_force(case, method):
    df, model = case
    masker, plan, ctx, ow, dep, expls, _ = _chain(df, model, method)
    n = masker.n
    t = _table(df, model, masker, 0)
    phi, I_true = I.exact_from_table(t)
    e = expls[0]
    full = 2 ** n - 1
    assert e.prediction == pytest.approx(model.predict_proba(df.iloc[[0]])[0, 1], abs=1e-12)
    assert e.baseline == pytest.approx(model.predict_proba(df.iloc[100:115])[:, 1].mean(), abs=1e-12)
    assert e.values.sum() == pytest.approx(e.prediction - e.baseline, abs=1e-12)
    np.testing.assert_allclose(e.alone, [t[1 << i] - t[0] for i in range(n)], atol=1e-12)
    np.testing.assert_allclose(e.full_context, [t[full] - t[full - (1 << i)] for i in range(n)], atol=1e-12)
    pa = np.array([[0.0 if i == j else t[(1 << i) | (1 << j)] - t[1 << i] - t[1 << j] + t[0]
                    for j in range(n)] for i in range(n)])
    np.testing.assert_allclose(e.pair_absent, pa, atol=1e-12)
    np.testing.assert_allclose(e.pair_index.sum(axis=1), e.interaction_total, atol=1e-10)
    # cost accounting agrees across planning, masking, evaluation and explanation
    assert e.n_evaluations == plan.n_evaluations and e.n_predictions == plan.n_predictions
    assert masker.n_predictions == plan.n_predictions * N_ROWS
    assert masker.n_model_calls == plan.n_model_calls
    assert e.output_kind == plan.output_kind == ctx.output_kind == "probability"
    assert dep is not None and dep.fired
    assert any(c.id == "I5" for c in e.verdict.checks)
    if plan.method == "enumeration":
        np.testing.assert_allclose(e.values, phi, atol=1e-12)
        np.testing.assert_allclose(e.pair_index, I_true - np.diag(np.diag(I_true)), atol=1e-12)
        assert e.guarantees["values"] == G_ALL
    for s in (repr(e), str(e), e.text(), str(e.verdict), e.verdict.long()):
        assert not wording_violations(s), s


def test_chain_set_reductions_persist(case, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shapcub import explanation_set as ESm
    from shapcub import persist
    from shapcub import reductions as R
    df, model = case
    masker, plan, ctx, ow, dep, expls, rows = _chain(df, model, "hybrid")
    n = masker.n
    b = ESm.SetBuilder(plan, N_ROWS, names=masker.feature_names, groups=masker.groups,
                       is_group=masker.is_group, categorical=masker.categorical, categories=masker.categories,
                       index=list(df.index[:N_ROWS]), output_name=masker.output_name,
                       output_kind=masker.output_kind, output_words=ow, model_name=masker.model_name,
                       reference=f"average over {masker.background_rows} background rows",
                       verdict_context=ctx, provenance={"background_sha1": masker.background_sha1})
    for r, (e, (d, c)) in enumerate(zip(expls, rows)):
        b.add(r, e, data=d, codes=c)
    es = b.finish(n_model_calls=masker.n_model_calls, n_predictions=masker.n_predictions)
    V = np.array([e.values for e in expls])
    np.testing.assert_array_equal(es.values, V)
    np.testing.assert_array_equal(es.data, masker.data)
    np.testing.assert_array_equal(es.codes, masker.codes)
    for i in (0, N_ROWS - 1):
        ei = es[i]
        for f in ("values", "raw_values", "alone", "full_context", "pairs_part", "higher_part"):
            np.testing.assert_array_equal(getattr(ei, f), getattr(expls[i], f))
        for f in ("pair_absent", "pair_present", "pair_index"):     # float32 storage
            np.testing.assert_allclose(getattr(ei, f), getattr(expls[i], f), rtol=1e-6, atol=1e-9)
        assert ei.verdict == expls[i].verdict
        assert ei.diagnostics.tobytes() == expls[i].diagnostics.tobytes()
        assert ei.display_values == list(es.display[i])
        if i == 0:                      # the chain passes masker.display_values, which are row 0's
            assert ei.text() == expls[i].text()
        ei.plot()
        plt.close("all")
    imp = R.importance(es)
    np.testing.assert_allclose(imp.reliance, np.abs(V).mean(0))
    np.testing.assert_allclose(imp.alone + imp.pairs + imp.larger_groups, imp.reliance)
    im = R.interaction_matrix(es)
    off = ~np.eye(n, dtype=bool)
    idx = np.array([e.pair_index for e in expls])
    np.testing.assert_allclose(im.mean_signed[off], idx.mean(0)[off], atol=1e-7)
    np.testing.assert_allclose(np.nansum(im.mean_signed, 1), es.interaction_total.mean(0), atol=1e-6)
    j, score, src = R.dependence_partner(es, 0)
    assert src == "pair index" and score == pytest.approx(np.abs(idx[:, 0, j]).mean(), rel=1e-6)
    av = R.average(es)
    np.testing.assert_allclose(av.values, V.mean(0))
    gd = R.group_difference(es, np.arange(N_ROWS) < 4, n_boot=50)
    np.testing.assert_allclose(gd["diff"], V[:4].mean(0) - V[4:].mean(0))
    colour = masker.feature_names.index("colour")
    assert R.feature_colours(es, colour).kind == "categorical"
    assert R.feature_colours(es, 0).kind == "numeric"
    assert not wording_violations(repr(es)) and not wording_violations(str(es.verdict))
    # through the real chain: labels of the frame, shap codes, model echo at 100 columns
    assert es.verdict.worst_labels == tuple(str(df.index[i]) for i in es.verdict.worst_rows)
    for obj in (expls[0], es):
        lines = repr(obj).split("\n")
        assert max(len(x) for x in lines) <= 100
        assert "(features replaced independently)" in repr(obj) and "players removed" not in repr(obj)
    shap = pytest.importorskip("shap")
    sh = es.to_shap()
    np.testing.assert_array_equal(sh.data[:, colour], es.codes[:, colour].astype(float))
    assert set(sh.display_data[:, colour]) <= set(es.categories["colour"])
    ax = shap.plots.scatter(sh[:, "colour"], show=False)
    assert {t.get_text() for t in ax.get_xticklabels()} <= set(es.categories["colour"])
    plt.close("all")
    shap.plots.beeswarm(sh, show=False)
    plt.close("all")
    for obj in (expls[0], es):
        back = persist.load(persist.save(obj, tmp_path / type(obj).__name__))
        assert repr(back) == repr(obj)
        np.testing.assert_array_equal(back.values, obj.values)


# ------------------------------------------------------------------ interface conformance
def test_imports_stay_lazy():
    mods = ["shapcub", "shapcub._common", "shapcub._types", "shapcub.style", "shapcub.masking",
            "shapcub.evaluation", "shapcub.sampling", "shapcub.interactions", "shapcub.diagnostics",
            "shapcub.planning", "shapcub.explanation", "shapcub.explanation_set", "shapcub.persist",
            "shapcub.reductions", "shapcub.text", "shapcub.plots", "shapcub.text_global",
            "shapcub.plots_global", "shapcub.plots_pairs", "shapcub.api"]
    code = ("import importlib, sys\n"
            f"for m in {mods!r}: importlib.import_module(m)\n"
            "print(sorted(k for k in ('pandas', 'matplotlib', 'shap', 'shapiq') if k in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert out.stdout.strip() == "[]"



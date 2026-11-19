"""The user-facing material (README.md, docs/, notebooks/, examples/) is complete, free of private details and in step.

- every relative link and image in README.md, docs/*.md and the notebooks' markdown cells resolves
  (the file exists; a #fragment pointing into a Markdown file names one of its headings);
- no file of that material, outputs of the notebooks and their previews included, contains an
  absolute path, the local user name, an e-mail address or the URL of a code-hosting account; links
  to well-known projects (shap, shapiq), to the two repositories of this work (shapcub,
  arrayshap-paper) and the author's name and public e-mail address are allowed;
- each notebooks/<name>.ipynb is under 8 MB, every code cell ran, and no output is an error;
- (slow) every notebook executes top to bottom in a fresh kernel without error.
"""
from __future__ import annotations

import getpass
import importlib.util
import json
import re
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
NB = ROOT / "notebooks"
MARKDOWN = [ROOT / "README.md", *sorted(DOCS.glob("*.md"))]
NOTEBOOKS = sorted(NB.glob("*.ipynb"))
MAX_NOTEBOOK_BYTES = 8 * 1024 * 1024
# The user guide, the notebooks and the examples are in the repository, not in the sdist (MANIFEST.in);
# the tests that read them skip in a tree without them.
FULL_TREE = (DOCS / "index.md").is_file() and NB.is_dir() and (ROOT / "examples").is_dir()
needs_full_tree = pytest.mark.skipif(not FULL_TREE, reason="needs docs/, notebooks/ and examples/ of the "
                                                           "repository (not in the sdist)")


def _cell_text(cell) -> str:
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else src


def _code(nb_path: Path) -> str:
    """All code cells of a notebook, one after the other."""
    cells = json.loads(nb_path.read_text(encoding="utf-8"))["cells"]
    return "\n".join(_cell_text(c) for c in cells if c["cell_type"] == "code")


# ------------------------------------------------------------------ links and images
_FENCE = re.compile(r"^```.*?^```", re.S | re.M)
_CODE_SPAN = re.compile(r"`[^`\n]*`")
_LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_HTML_REF = re.compile(r"""<(?:img|a)\b[^>]*?\b(?:src|href)\s*=\s*["']([^"']+)["']""", re.I)


def _strip_code(text: str) -> str:
    return _CODE_SPAN.sub("", _FENCE.sub("", text))


def _targets(text: str) -> list[str]:
    body = _strip_code(text)
    return _LINK.findall(body) + _HTML_REF.findall(body)


def _slug(heading: str) -> str:
    """GitHub's anchor of a heading: lower case, punctuation dropped, spaces to hyphens."""
    s = re.sub(r"`([^`]*)`", r"\1", heading.strip())
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)          # a link in a heading keeps its text
    s = s.lower()
    s = "".join(ch for ch in s if ch.isalnum() or ch in " -_")
    return s.replace(" ", "-")


def _anchors(md: Path) -> set[str]:
    seen: dict[str, int] = {}
    out = set()
    for line in _FENCE.sub("", md.read_text(encoding="utf-8")).splitlines():
        m = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if not m:
            continue
        base = _slug(m.group(1))
        k = seen.get(base, 0)
        seen[base] = k + 1
        out.add(base if k == 0 else f"{base}-{k}")
    for m in re.finditer(r"""<a\s+(?:name|id)=["']([^"']+)["']""", md.read_text(encoding="utf-8")):
        out.add(m.group(1))
    return out


def _link_sources():
    """(label, text, folder the links are relative to, file itself) for every Markdown text."""
    for md in MARKDOWN:
        yield md.relative_to(ROOT).as_posix(), md.read_text(encoding="utf-8"), md.parent, md
    for nb in NOTEBOOKS:
        cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
        for k, cell in enumerate(cells):
            if cell["cell_type"] == "markdown":
                yield f"{nb.relative_to(ROOT).as_posix()} cell {k}", _cell_text(cell), nb.parent, None


def _broken_links() -> list[str]:
    broken = []
    for label, text, folder, self_path in _link_sources():
        for target in _targets(text):
            if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I):      # http:, https:, mailto:, ...
                continue
            path, _, frag = target.partition("#")
            if not path:
                if self_path is not None and frag and frag not in _anchors(self_path):
                    broken.append(f"{label}: #{frag} names no heading")
                continue
            if path.startswith("/"):
                broken.append(f"{label}: {target} is absolute")
                continue
            dest = (folder / path).resolve()
            if not dest.exists():
                broken.append(f"{label}: {target} does not exist")
            elif frag and dest.suffix == ".md" and frag not in _anchors(dest):
                broken.append(f"{label}: {target} names no heading of {path}")
    return broken


def test_material_has_links_to_check():
    assert sum(len(_targets(t)) for _, t, _, _ in _link_sources()) > 50


@needs_full_tree
def test_every_relative_link_and_image_resolves():
    broken = _broken_links()
    assert not broken, "broken links:\n" + "\n".join(broken)


def test_link_checker_catches_a_broken_link(tmp_path):
    md = tmp_path / "page.md"
    md.write_text("# Title\n\n[ok](#title) [bad](#nope) ![img](missing.png) `[code](no.md)`\n", encoding="utf-8")
    targets = _targets(md.read_text(encoding="utf-8"))
    assert targets == ["#title", "#nope", "missing.png"]
    assert _anchors(md) == {"title"}
    assert _slug("Composite: `expl.plot()`") == "composite-explplot"
    assert _slug("Group difference: `es.plot.group_difference(mask)`") == "group-difference-esplotgroup_differencemask"


# ------------------------------------------------------------------ private details
_ALLOWED_URL = re.compile(
    r"https?://(?:www\.)?(?:"
    r"github\.com/(?:shap/shap|mmschlk/shapiq)(?:[/#?][^\s\"')\]]*)?(?=[\s\"')\]]|$)"
    r"|(?:shap|shapiq)\.readthedocs\.io"
    r"|pypi\.org/project/(?:shap|shapiq)/?"
    r"|github\.com/[A-Za-z0-9-]+/(?:shapcub|arrayshap-paper)(?:[/#?][^\s\"')\]]*)?(?=[\s\"')\]]|$)"
    r")", re.I)
_HOSTING = re.compile(
    r"(?:https?://|git@|www\.)?(?:github\.com|gitlab\.com|bitbucket\.org|codeberg\.org|sr\.ht|"
    r"huggingface\.co|github\.io|gitlab\.io|zenodo\.org|osf\.io|anonymous\.4open\.science)"
    r"[/:][^\s\"')\]>]*", re.I)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
_ABS_PATH = re.compile(
    r"(?:/(?:Users|home)/[A-Za-z0-9._-]+(?:/|\b)"            # macOS / Linux home folders
    r"|/private/(?:var|tmp)/|/var/folders/|/tmp/[A-Za-z0-9._-]+/"
    r"|\b[A-Za-z]:\\\\?(?:Users|Documents and Settings)\\)")
_COMMON_USERS = {"user", "users", "root", "runner", "admin", "jovyan", "home", "test", "docs"}
_SCANNED_SUFFIXES = {".md", ".py", ".ipynb", ".txt", ".png", ".csv", ".json", ".out", ".svg", ".html",
                     ".tex", ".yml", ".yaml", ".cfg", ".toml"}


def _scanned_files() -> list[Path]:
    files = [ROOT / "README.md"]
    for folder in (DOCS, NB, ROOT / "examples"):
        files += [p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                  and not p.name.startswith(".") and p.suffix.lower() in _SCANNED_SUFFIXES]
    return sorted(files)


def _identity_patterns() -> list[re.Pattern]:
    pats = [re.compile(re.escape(str(Path.home())))]
    try:
        name = getpass.getuser()
    except Exception:                      # no user name available: nothing more to look for
        name = ""
    if len(name) >= 4 and name.lower() not in _COMMON_USERS:
        pats.append(re.compile(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", re.I))
    return pats


# public on purpose: the author's name and address
_PUBLIC = ("Gonzalo Uribarri", "gonzalo.uribarri@dsv.su.se")


def _leaks(text: str) -> list[str]:
    for s in _PUBLIC:
        text = text.replace(s, " ")
    found = []
    found += [f"absolute path {m.group(0)!r}" for m in _ABS_PATH.finditer(text)]
    found += [f"e-mail address {m.group(0)!r}" for m in _EMAIL.finditer(text)
              if not m.group(0).lower().endswith((".png", ".svg", ".py", ".md"))]
    for m in _HOSTING.finditer(text):
        start = max(0, m.start() - 8)
        window = text[start:m.end() + 1]
        if not _ALLOWED_URL.search(window):
            found.append(f"code-hosting URL {m.group(0)!r}")
    for pat in _identity_patterns():
        found += [f"user name or home folder {m.group(0)!r}" for m in pat.finditer(text)]
    return found


def test_material_has_no_private_details():
    problems = []
    for path in _scanned_files():
        raw = path.read_bytes()
        if path.suffix.lower() == ".png":
            text = raw.decode("latin-1")             # metadata chunks only can hold text
        else:
            text = raw.decode("utf-8", errors="replace")
        problems += [f"{path.relative_to(ROOT).as_posix()}: {p}" for p in _leaks(text)]
    assert not problems, "private details:\n" + "\n".join(problems[:50])


def test_leak_checker_catches_leaks():
    assert _leaks("see /Users/somebody/project/x.py")
    assert _leaks("file /home/jdoe/x")
    assert _leaks(r"C:\Users\jdoe\x")
    assert _leaks("/private/var/folders/ab/T/x")
    assert _leaks("mail jane.doe@university.edu")
    assert _leaks("https://github.com/someone/otherproject")
    assert _leaks("git@github.com:someone/shapcub.git")
    assert _leaks("https://someone.github.io/shapcub")
    assert _leaks(f"run by {Path.home()}/x")
    assert not _leaks("https://github.com/shap/shap and https://shapiq.readthedocs.io and "
                      "https://pypi.org/project/shapiq/")
    assert not _leaks("https://github.com/someone/arrayshap-paper and Gonzalo Uribarri, gonzalo.uribarri@dsv.su.se")
    assert not _leaks('assert "/Users/" not in out')   # a check for paths is not a path
    assert not _leaks("scores 2@1 and x@y")


# ------------------------------------------------------------------ notebooks
@needs_full_tree
def test_the_notebooks_are_there():
    assert len(NOTEBOOKS) >= 6


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_is_small_and_executed(nb_path):
    size = nb_path.stat().st_size
    assert size < MAX_NOTEBOOK_BYTES, f"{nb_path.name} is {size / 1e6:.1f} MB"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(c.get("execution_count") for c in code), f"{nb_path.name} has cells that never ran"
    errors = [o for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors, f"{nb_path.name}: {errors[0].get('ename')}: {errors[0].get('evalue')}"


def _adult_census_missing() -> str | None:
    """Why Adult census cannot be read offline here (None when it can): the notebooks that use it read
    the copy cached by shapiq_benchmark (examples/_data.py, the same checks) and never download it."""
    try:
        import shapiq_benchmark.datasets  # noqa: F401
        from shapiq_benchmark.datasets._tabular import get_data_dir
    except ImportError:
        return "the package shapiq_benchmark is not installed"
    if not (Path(get_data_dir()) / "tabular" / "adult_census.csv").exists():
        return "Adult census is not in shapiq_benchmark's cache (tabular/adult_census.csv)"
    return None


# Notebooks that need pretrained weights already in the Hugging Face cache (they set HF_HUB_OFFLINE and
# stop with a message otherwise; the test then skips). All Apache-2.0; sizes in the notebooks.
NOTEBOOK_WEIGHTS = {
    "05_images": ["microsoft/resnet-18"],
    "06_text": ["distilbert/distilbert-base-uncased-finetuned-sst-2-english",
                "HuggingFaceTB/SmolLM2-135M-Instruct"],
}


def _weights_missing(stem: str) -> str | None:
    """Why the notebook's weights cannot be read offline here (None when they can)."""
    needed = NOTEBOOK_WEIGHTS.get(stem, [])
    if not needed:
        return None
    for pkg in ("torch", "transformers", "huggingface_hub"):
        if importlib.util.find_spec(pkg) is None:
            return f"the package {pkg} is not installed"
    from huggingface_hub import try_to_load_from_cache
    missing = [m for m in needed if not isinstance(try_to_load_from_cache(m, "model.safetensors"), str)]
    return f"{', '.join(missing)} not in the Hugging Face cache" if missing else None


@needs_full_tree
def test_weights_registry_names_the_notebooks_models():
    for stem, ids in NOTEBOOK_WEIGHTS.items():
        text = _code(NB / f"{stem}.ipynb")
        assert "HF_HUB_OFFLINE" in text and all(m in text for m in ids), stem


MAX_NOTEBOOK_SECONDS = 120


@pytest.mark.slow
@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: p.stem)
def test_every_notebook_executes(nb_path):
    """Executes the notebook in memory (nothing is written back) in a fresh kernel, with notebooks/
    as its working directory."""
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    if "load_adult" in _code(nb_path) and (why := _adult_census_missing()):
        pytest.skip(f"{nb_path.stem} reads Adult census offline and {why}; nothing is downloaded "
                    "(examples/_data.py says how to cache it)")
    if why := _weights_missing(nb_path.stem):
        pytest.skip(f"{nb_path.stem} needs pretrained weights offline and {why}; nothing is downloaded "
                    "(the notebook says how to get them)")
    nb = nbformat.read(nb_path, as_version=4)
    client = nbclient.NotebookClient(nb, timeout=MAX_NOTEBOOK_SECONDS, kernel_name="python3",
                                     resources={"metadata": {"path": str(NB)}})
    t0 = time.perf_counter()
    client.execute()
    seconds = time.perf_counter() - t0
    assert seconds < MAX_NOTEBOOK_SECONDS, f"{nb_path.name} took {seconds:.0f} s"

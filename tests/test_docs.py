"""Every public name has a place in the API reference (``docs/api/*.md``).

The API pages list their objects in tables whose first column is an ``{obj}``
role; ``docs/api_objects.py`` collects those tables into the page the
per-object stubs are generated from.
"""

import ast
import importlib.util
import json
from importlib import import_module
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parent.parent / "docs"
API = DOCS / "api"

#: Public modules and the names of theirs that are modules or data, not entries.
MODULES = {
    "bartorch": {
        "__version__",
        "apps",
        "cli",
        "interop",
        "io",
        "learning",
        "linop",
        "nlop",
        "optim",
        "priors",
        "tools",
    },
    "bartorch.learning": set(),
    "bartorch.linop": set(),
    "bartorch.nlop": set(),
    "bartorch.optim": set(),
    "bartorch.priors": set(),
    "bartorch.tools": set(),
    "bartorch.apps": set(),
    "bartorch.cli": set(),
    "bartorch.io": set(),
    "bartorch.interop": set(),
}


def _public(module: str) -> set[str]:
    return set(import_module(module).__all__)


def _api_objects():
    """``docs/api_objects.py``, which is not a package module."""
    spec = importlib.util.spec_from_file_location("api_objects", DOCS / "api_objects.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _listed() -> dict[str, set[str]]:
    """Names listed in the API pages' object tables, by module."""
    return {module: set(names) for module, names in _api_objects().collect(API).items()}


@pytest.mark.parametrize("module", sorted(MODULES))
def test_every_public_name_is_in_the_reference(module):
    public = _public(module) - MODULES[module]
    missing = public - _listed().get(module, set())
    assert not missing, f"{module}: not in docs/api: {sorted(missing)}"


@pytest.mark.parametrize("module", sorted(MODULES))
def test_the_reference_lists_nothing_that_is_not_public(module):
    extra = _listed().get(module, set()) - _public(module)
    assert not extra, f"{module}: listed in docs/api but not public: {sorted(extra)}"


def test_the_object_index_generates_a_page_for_every_listed_object():
    """The holder page carries every table entry under its module's autosummary."""
    objects = _api_objects()
    blocks = objects.collect(API)
    text = objects.render(blocks)
    assert text.startswith(":orphan:")
    for module, names in blocks.items():
        assert f".. currentmodule:: {module}" in text
        for name in names:
            assert f"\n   {name}\n" in text, f"{module}.{name} has no stub"


def test_tools_reference_is_organized_by_reconstruction_task():
    """The Tools index contains topic links rather than a flat object catalogue."""
    index = API / "tools.md"
    topics = [
        "tools-coils",
        "tools-parallel-imaging",
        "tools-sampling",
        "correct",
        "motion",
        "tools-image",
        "tools-test-data",
        "tools-compatibility",
    ]
    assert _toctree(index) == topics
    assert not _api_objects()._OBJECT.search(index.read_text(encoding="utf-8"))
    seen = []
    for topic in topics:
        text = (API / f"{topic}.md").read_text(encoding="utf-8")
        seen.extend(_api_objects()._OBJECT.findall(text))
    assert len(seen) == len(set(seen))
    assert set(seen) == {f"bartorch.tools.{name}" for name in _public("bartorch.tools")}


def test_api_pages_carry_no_visible_autosummary():
    """Object lists are human-written tables; autosummary runs on the hidden holder page."""
    for page in API.glob("*.md"):
        assert ".. autosummary::" not in page.read_text(), page.name


def _sections(page: Path) -> int:
    """The number of ``##`` sections of a Markdown page, outside code fences."""
    count, fenced = 0, False
    for line in page.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and line.startswith("## "):
            count += 1
    return count


@pytest.mark.parametrize(
    "page",
    sorted(p.name for p in (DOCS / "explanations").glob("*.md") if p.name != "index.md"),
)
def test_an_explanation_page_opens_with_a_tldr_and_ends_in_pointer_boxes(page):
    text = (DOCS / "explanations" / page).read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    assert lines[0].startswith("# "), page
    assert lines[1:3] == ["```{admonition} TL;DR", ":class: tldr"], page
    assert "## Capabilities" not in text, page
    assert ":::{note}" in text and ":::{tip}" in text, page


def test_the_explanations_index_is_one_table_over_every_page():
    text = (DOCS / "explanations" / "index.md").read_text(encoding="utf-8")
    pages = sorted(p.stem for p in (DOCS / "explanations").glob("*.md") if p.stem != "index")
    for page in pages:
        assert f"{{doc}}`{page}`" in text, page


def test_landing_and_api_pages_carry_no_tldr():
    pages = [*API.glob("*.md"), DOCS / "explanations" / "index.md", DOCS / "index.md"]
    for page in pages:
        assert "TL;DR" not in page.read_text(encoding="utf-8"), page.name


def _colab():
    """``docs/colab.py``, which is not a package module."""
    spec = importlib.util.spec_from_file_location("colab", DOCS / "colab.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_EXAMPLE_PAGE = """.. _sphx_glr_auto_examples_01-basics_01-from-kspace-to-image.py:


=====================
From k-space to image
=====================

Reconstruction of an undersampled Cartesian acquisition.
"""


def test_an_example_page_carries_the_colab_badge_under_its_title():
    colab = _colab()
    text = colab.with_badge(
        _EXAMPLE_PAGE, "auto_examples/01-basics/01-from-kspace-to-image", "latest"
    )
    title_end = text.index("=====================\n\n", text.index("From k-space")) + 22
    badge = text.index("colab-badge.svg")
    assert title_end < badge < text.index("Reconstruction of")
    assert "blob/gh-pages/latest/_colab/01-basics/01-from-kspace-to-image.ipynb" in text
    section = colab.with_badge(_EXAMPLE_PAGE, "auto_examples/01-basics/index", "latest")
    assert section == _EXAMPLE_PAGE


def test_the_colab_notebook_is_the_gallery_notebook_after_a_setup_cell(tmp_path):
    """The downloadable notebook is left alone; the Colab copy installs first."""
    colab = _colab()
    notebook = {"cells": [{"cell_type": "code", "source": ["import bartorch"]}], "nbformat": 4}
    source = tmp_path / "docs" / "auto_examples" / "06-learning" / "01-modl.ipynb"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(notebook))

    assert colab.write(tmp_path / "docs", tmp_path / "site", "v1.2.3") == 1
    copy = json.loads((tmp_path / "site" / "_colab" / "06-learning" / "01-modl.ipynb").read_text())
    assert json.loads(source.read_text()) == notebook
    install = "".join(copy["cells"][1]["source"])
    assert install.startswith("%pip install")
    assert "bartorch==1.2.3" in install and "deepinv" in install
    assert copy["cells"][2:] == notebook["cells"]
    assert "bartorch " in colab.setup_cells("01-basics", "latest")[1]["source"][0] + " "


def test_a_colab_notebook_importing_the_gallery_style_writes_it_first():
    colab = _colab()
    notebook = {"cells": [{"cell_type": "code", "source": ["from gallery_style import domain"]}]}
    cells = colab.colab_notebook(notebook, "01-basics", "latest")["cells"]
    assert cells[2]["source"][0].startswith("%%writefile gallery_style.py\n")
    assert "def domain" in cells[2]["source"][0]
    assert cells[3:] == notebook["cells"]


def _toctree(page: Path) -> list[str]:
    """The entries of the toctrees of a Markdown page."""
    entries, inside = [], False
    for line in page.read_text(encoding="utf-8").splitlines():
        if line.startswith("```{toctree}"):
            inside = True
        elif inside and line.startswith("```"):
            inside = False
        elif inside and line.strip() and not line.startswith(":"):
            entries.append(line.strip())
    return entries


def test_the_user_guide_sections_follow_the_shared_layout():
    user = DOCS / "user-guide"
    assert sorted(p.name for p in user.glob("*.md")) == ["command-line.md", "index.md"]
    text = (user / "index.md").read_text(encoding="utf-8")
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert headings == [
        "## Installation",
        "## Platforms",
        "## Limits",
        "## Getting help",
    ]


def test_the_developer_guide_is_one_page_with_the_shared_sections():
    developer = DOCS / "developer-guide"
    text = (developer / "index.md").read_text(encoding="utf-8")
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert headings == [
        "## Development install",
        "## Repo structure",
        "## Linting",
        "## Naming convention",
        "## Docstrings",
        "## Testing",
        "## Building the Documentation",
        "## Adding new Examples",
        "## Pull requests",
        "## Release strategy",
        "## Compatibility",
    ]
    assert sorted(p.name for p in developer.glob("*.md")) == [
        "bart-fork.md",
        "capabilities.md",
        "documentation.md",
        "index.md",
        "layout.md",
        "maintenance.md",
        "source-builds.md",
        "terminology.md",
    ]
    assert _toctree(developer / "index.md") == [
        "bart-fork",
        "capabilities",
        "documentation",
        "layout",
        "maintenance",
        "source-builds",
        "terminology",
    ]


def _gallery_sections() -> list[str]:
    """``GALLERY_SECTIONS`` of ``docs/conf.py``, read without executing it."""
    tree = ast.parse((DOCS / "conf.py").read_text(encoding="utf-8"))
    for node in tree.body:
        target = getattr(node, "targets", [None])[0]
        if isinstance(node, ast.Assign) and getattr(target, "id", "") == "GALLERY_SECTIONS":
            return [Path(s).name for s in ast.literal_eval(node.value)]
    raise AssertionError("docs/conf.py defines no GALLERY_SECTIONS")


#: The gallery sections that are the course, read in order; the rest are Tours.
COURSE_SECTIONS = 6

GALLERY = DOCS / "examples"
SCRIPTS = DOCS / "gallery"


def _examples(sections: list[str]) -> list[str]:
    """The example pages of the given gallery sections, in the order sphinx-gallery writes them."""
    return [
        f"/auto_examples/{section}/{script.stem}"
        for section in sections
        for script in sorted((SCRIPTS / section).glob("*.py"))
    ]


def _linked(text: str) -> list[str]:
    """The pages linked from the first column of the tables in a Markdown text, in order."""
    return [
        line.split("`")[1].rsplit("<", 1)[-1].rstrip(">")
        for line in text.splitlines()
        if line.startswith("| {doc}`")
    ]


def test_the_gallery_sections_are_the_directories_on_disk():
    on_disk = sorted(p.parent.name for p in SCRIPTS.glob("*/README.rst"))
    assert sorted(_gallery_sections()) == on_disk


def test_the_course_page_lists_and_holds_every_lesson_in_order():
    lessons = _examples(_gallery_sections()[:COURSE_SECTIONS])
    assert _linked((GALLERY / "course.md").read_text(encoding="utf-8")) == lessons
    assert _toctree(GALLERY / "course.md") == lessons


def test_the_tours_page_lists_and_holds_every_tour_in_order():
    tours = _examples(_gallery_sections()[COURSE_SECTIONS:])
    assert tours, "there are no tours"
    assert _linked((GALLERY / "tours.md").read_text(encoding="utf-8")) == tours
    assert _toctree(GALLERY / "tours.md") == tours


def test_the_examples_page_leads_to_the_course_and_then_the_tours_without_repeating_them():
    """Examples > Course > lessons and Examples > Tours > tours, as the sidebar reads."""
    text = (GALLERY / "index.md").read_text(encoding="utf-8")
    assert text.index("\n## Course\n") < text.index("\n## Tours\n")
    assert _linked(text) == []
    assert _toctree(GALLERY / "index.md") == ["course", "tours"]


def test_the_gallery_root_is_an_orphan_outside_the_navigation():
    """sphinx-gallery writes its root index as an orphan; nothing puts it back in a toctree."""
    for page in DOCS.rglob("*.md"):
        if "auto_examples" in page.parts or "generated" in page.parts:
            continue
        assert "auto_examples/index" not in _toctree(page), page


def test_the_sidebar_lists_the_seven_sections_in_order():
    assert _toctree(DOCS / "index.md") == [
        "user-guide/index",
        "examples/index",
        "explanations/index",
        "api/index",
        "technical-reference/index",
        "developer-guide/index",
        "misc/index",
    ]


@pytest.mark.parametrize("script", sorted(SCRIPTS.glob("*/*.py")), ids=lambda p: p.stem)
def test_gallery_has_learning_objectives(script):
    opening = ast.get_docstring(ast.parse(script.read_text(encoding="utf-8")))
    assert "**Learning objectives**\n\n- " in opening

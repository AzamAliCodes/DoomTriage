"""Unit tests for prepare_data.map_label and prepare_data.clean_text."""
import pytest

from prepare_data import clean_text, map_label


# ---- map_label: single-class mapping, multi-class and unmapped are dropped ----
def test_map_label_single_class():
    assert map_label(["Bug"], "scikit-learn/scikit-learn") == "bug"
    assert map_label(["Enhancement"], "scikit-learn/scikit-learn") == "feature"


def test_map_label_known_plus_unknown_resolves_to_single_class():
    # an unrelated maintainer label must not make the issue ambiguous
    assert map_label(["Bug", "needs-repro"], "scikit-learn/scikit-learn") == "bug"


def test_map_label_multi_class_is_dropped():
    # two labels resolving to two different classes -> ambiguous -> None
    assert map_label(["Bug", "Enhancement"], "scikit-learn/scikit-learn") is None
    assert map_label(["kind/bug", "kind/feature"], "kubernetes/kubernetes") is None


def test_map_label_unmapped_only_is_dropped():
    assert map_label(["xyz"], "scikit-learn/scikit-learn") is None


def test_map_label_empty_is_dropped():
    assert map_label([], "pandas-dev/pandas") is None


def test_map_label_per_repo_tables():
    assert map_label(["Docs"], "pandas-dev/pandas") == "documentation"
    assert map_label(["Usage"], "pandas-dev/pandas") == "question"
    assert map_label(["doc"], "nodejs/node") == "documentation"
    assert map_label(["kind/support"], "kubernetes/kubernetes") == "question"
    assert map_label(["kind/documentation"], "kubernetes/kubernetes") == "documentation"


def test_map_label_unknown_repo_is_safe():
    # a repo missing from config.REPOS is a loud contract error, not a silent drop
    with pytest.raises(KeyError):
        map_label(["Bug"], "unknown/repo")


# ---- clean_text: boilerplate stripping, whitespace, cap ----
def test_clean_text_joins_title_and_body():
    assert clean_text("Hello", "World") == "Hello World"


def test_clean_text_strips_markdown_boilerplate():
    body = ("# Heading\n### Sub-heading\n**Bold intro**\n<!-- hidden comment -->\n"
            "- [ ] unchecked task\n- [x] done task\nreal content line")
    t = clean_text("Title", body)
    assert "Heading" not in t
    assert "Sub-heading" not in t
    assert "Bold intro" not in t
    assert "hidden comment" not in t
    assert "unchecked task" not in t
    assert "done task" not in t
    assert "real content line" in t
    assert "Title" in t


def test_clean_text_collapses_whitespace_and_carriage_returns():
    assert clean_text("A", "B\r\nC   D\tE") == "A B C D E"


def test_clean_text_caps_length_at_4000():
    t = clean_text("T", "x" * 10000)
    assert len(t) <= 4000


def test_clean_text_empty_body():
    assert clean_text("Just a title", "") == "Just a title"

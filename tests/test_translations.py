"""All texts of the graphical interface must be translated."""

import ast
import gettext
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_texts():
    """Return all texts given to the function '_'."""
    texts = set()
    for name in ("view.py", "analysis_windows.py"):
        with open(os.path.join(ROOT, name), encoding="utf-8") as file:
            tree = ast.parse(file.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_":
                texts.add(ast.literal_eval(node.args[0]))
    return texts


@pytest.mark.parametrize("language", ["fr", "eo"])
def test_translations(language):
    translations = gettext.translation(
        "interekt", os.path.join(ROOT, "locales"), languages=[language])
    missing = [text for text in get_texts() if text not in translations._catalog]
    assert missing == []

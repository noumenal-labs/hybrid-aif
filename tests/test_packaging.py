"""Packaging metadata and PEP 561 marker checks."""

import importlib.metadata
import importlib.resources
import tomllib
from pathlib import Path

_PROJECT = tomllib.loads(
    (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
)["project"]


def test_py_typed_marker_is_present():
    """The package ships the marker that its ``Typing :: Typed`` classifier declares."""
    marker = importlib.resources.files("hybrid_aif").joinpath("py.typed")
    assert marker.is_file()
    assert "Typing :: Typed" in _PROJECT["classifiers"]


def test_pyproject_python_floor_matches_jax_floor():
    """The floor is the one the installed jax declares: a jax release that drops a Python
    version fails here until the floor follows it."""
    assert _PROJECT["requires-python"] == importlib.metadata.metadata("jax")["Requires-Python"]

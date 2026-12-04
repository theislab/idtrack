"""The tool that runs the tutorial notebooks, ``tools/run_notebooks.py``.

What needs no kernel (the check of a notebook as written: one run in order, no error, no place of the machine; the
choice of notebooks; the rewriting of paths) is tested everywhere the tools are. What runs a notebook needs ``nbclient``
and ``ipykernel`` (the development environment) and is skipped where they are missing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests._tools import TOOLS, load_tool

# The test of an installed wheel copies the tests without the rest of the repository (.github/scripts/test_wheel.sh).
pytestmark = pytest.mark.skipif(not TOOLS.is_dir(), reason="tools/ is not beside the tests")


def _notebook(*cells: tuple[str, int | None, list[dict]]) -> dict:
    """A notebook of code cells, each ``(source, execution_count, outputs)``."""
    return {
        "cells": [
            {"cell_type": "markdown", "id": "m0", "metadata": {}, "source": ["# A notebook"]},
            *(
                {
                    "cell_type": "code",
                    "execution_count": count,
                    "id": f"c{i}",
                    "metadata": {},
                    "outputs": outputs,
                    "source": [source],
                }
                for i, (source, count, outputs) in enumerate(cells)
            ),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _stream(text: str) -> dict:
    return {"name": "stdout", "output_type": "stream", "text": [text]}


def _write(path: Path, notebook: dict) -> Path:
    path.write_text(json.dumps(notebook), encoding="utf-8")
    return path


def test_check_passes_a_record_of_one_run(tmp_path):
    """A notebook whose code cells were run once, in order, without an error, passes the check."""
    tool = load_tool("run_notebooks")
    path = _write(tmp_path / "a.ipynb", _notebook(("print(1)", 1, [_stream("1\n")]), ("x = 2", 2, [])))
    assert tool.main(["--check", str(path)]) == 0


@pytest.mark.parametrize(
    "cells, problem",
    [
        ((("print(1)", None, []),), "execution count None, expected 1"),
        ((("print(1)", 1, []), ("print(2)", 3, [])), "execution count 3, expected 2"),
        (
            (("1/0", 1, [{"output_type": "error", "ename": "ZeroDivisionError", "evalue": "", "traceback": []}]),),
            "an error (ZeroDivisionError)",
        ),
    ],
)
def test_check_fails_a_notebook_not_run_in_order_or_with_an_error(tmp_path, capsys, cells, problem):
    """A cell not run, a cell run out of order and an error output each fail the check, named."""
    tool = load_tool("run_notebooks")
    path = _write(tmp_path / "a.ipynb", _notebook(*cells))
    assert tool.main(["--check", str(path)]) == 1
    assert problem in capsys.readouterr().out


@pytest.mark.parametrize("path", ["/home/someone/data", "/Users/someone/data", "C:\\Users\\someone\\data"])
def test_check_fails_an_output_that_holds_a_home_folders_path(tmp_path, capsys, path):
    """An output that prints an absolute path of a home folder (any machine's) fails the check, naming the cell."""
    tool = load_tool("run_notebooks")
    output = {"output_type": "execute_result", "data": {"text/plain": [repr(path)]}, "metadata": {}}
    path_ = _write(tmp_path / "a.ipynb", _notebook(("p", 1, [output])))
    assert tool.main(["--check", str(path_)]) == 1
    assert "cell 2" in capsys.readouterr().out  # the markdown cell is cell 1


def test_check_does_not_depend_on_who_runs_it(tmp_path, monkeypatch):
    """Words that are a user's or host's name somewhere (max, min, root) pass the check wherever it runs."""
    tool = load_tool("run_notebooks")
    monkeypatch.setattr(tool.getpass, "getuser", lambda: "max")
    monkeypatch.setattr(tool.socket, "gethostname", lambda: "root")
    text = "graph_homo_sapiens_assembly38_min48_max115.npz root idtrack/__init__.py /homeless/x\n"
    path = _write(tmp_path / "a.ipynb", _notebook(("p", 1, [_stream(text)])))
    assert tool.main(["--check", str(path)]) == 0


def test_the_tutorials_are_each_a_record_of_one_run():
    """Every tutorial of docs/_notebooks, as committed, is the record of one run."""
    tool = load_tool("run_notebooks")
    paths = tool.notebooks([])
    assert paths, "no notebook in docs/_notebooks"
    assert all(not p.name.startswith("_") for p in paths)
    assert tool.main(["--check"]) == 0


def test_a_notebook_named_without_its_suffix_is_found_and_an_unknown_one_stops(tmp_path):
    """A notebook is named by its file name with or without ``.ipynb``; an unknown name stops the tool."""
    tool = load_tool("run_notebooks")
    _write(tmp_path / "b.ipynb", _notebook())
    assert tool.notebooks(["b"], tmp_path) == [(tmp_path / "b.ipynb").resolve()]
    with pytest.raises(SystemExit, match="no notebook 'c'"):
        tool.notebooks(["c"], tmp_path)


def test_replace_rewrites_every_text_of_an_output():
    """A path is rewritten in a stream, a plain text and an HTML form; an image is left as it is."""
    tool = load_tool("run_notebooks")
    output = {
        "output_type": "display_data",
        "data": {"text/plain": ["/x/root/idtrack/a.py"], "text/html": "<p>/x/root/idtrack/a.py</p>", "image/png": "AA"},
        "text": "/x/root/idtrack/b.py",
    }
    tool._replace(output, "/x/root/", "")
    assert output["data"]["text/plain"] == ["idtrack/a.py"]
    assert output["data"]["text/html"] == "<p>idtrack/a.py</p>"
    assert output["text"] == "idtrack/b.py"
    assert output["data"]["image/png"] == "AA"


def _run(tool, tmp_path: Path, *cells: str) -> tuple[int, Path]:
    """Run a notebook of *cells* against a repository folder; return the exit status and the notebook's path."""
    repository = tmp_path / "work" / "repo"
    repository.mkdir(parents=True)
    path = _write(tmp_path / "n.ipynb", _notebook(*((cell, None, []) for cell in cells)))
    return tool.main(["--repository", str(repository), str(path), "--timeout", "120"]), path


def _outputs(path: Path) -> list[str]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(o.get("text", "")) for c in notebook["cells"] for o in c.get("outputs", [])]


@pytest.fixture
def kernel_tool():
    """The tool, where a notebook can be run (nbclient and a kernel of this interpreter)."""
    pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    return load_tool("run_notebooks")


def test_run_writes_the_outputs_with_the_repository_relative_and_this_checkouts_package(kernel_tool, tmp_path):
    """The kernel is the tool's interpreter, reads the repository by its name and imports this checkout."""
    status, path = _run(
        kernel_tool,
        tmp_path,
        "import os, sys\nprint(os.environ['IDTRACK_REPOSITORY'], os.path.isdir(os.environ['IDTRACK_REPOSITORY']))",
        "import idtrack\nprint(idtrack.__file__)",
        "print(sys.executable == os.environ['EXPECTED'])",
    )
    assert status == 0
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert [c["execution_count"] for c in notebook["cells"] if c["cell_type"] == "code"] == [1, 2, 3]
    outputs = _outputs(path)
    assert outputs[0] == "repo True\n"
    assert outputs[1] == os.path.join("idtrack", "__init__.py") + "\n"
    assert outputs[2] == "True\n"


@pytest.fixture(autouse=True)
def _expected_interpreter(monkeypatch):
    """The interpreter the kernel must be: the one that runs the tool."""
    import sys

    monkeypatch.setenv("EXPECTED", sys.executable)


def test_run_does_not_write_a_notebook_whose_cell_raises(kernel_tool, tmp_path, capsys):
    """A notebook whose cell raises is not written; the error is printed."""
    status, path = _run(kernel_tool, tmp_path, "print(1)", "raise ValueError('a cell that fails')")
    assert status == 1
    assert "a cell that fails" in capsys.readouterr().err
    assert _outputs(path) == []


def test_run_does_not_write_a_notebook_whose_output_holds_the_home_folder(kernel_tool, tmp_path, capsys):
    """A notebook whose output prints the home folder is not written."""
    status, path = _run(kernel_tool, tmp_path, "from pathlib import Path\nprint(Path.home())")
    assert status == 1
    assert "a place of this machine" in capsys.readouterr().err
    assert _outputs(path) == []

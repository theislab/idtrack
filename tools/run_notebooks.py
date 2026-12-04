#!/usr/bin/env python3
r"""Run the tutorial notebooks against a repository folder and write their outputs in place.

Usage (from the root of the repository, with the package importable and a Jupyter kernel installed: the development
environment of ``SETUP.md``)::

    python tools/run_notebooks.py --repository <folder> [notebook ...] [--mirror <folder>] [--timeout SECONDS]
    python tools/run_notebooks.py --check [notebook ...]

The tutorials (``docs/_notebooks/*.ipynb``) are shown by the documentation as they are written, never executed
during its build (``nbsphinx_execute = "never"`` in ``docs/conf.py``); every output a reader sees is written by this
tool. Each notebook (all of ``docs/_notebooks`` in the order of their names, or those named) is executed from its
first cell to its last in a fresh kernel of the interpreter that runs the tool (``sys.executable -m ipykernel_launcher``,
whatever kernels the machine has installed: the notebooks run in the environment the tool runs in, which must have
``ipykernel``), with:

- ``IDTRACK_REPOSITORY`` set to the repository folder's name and the kernel's working folder set to the folder that
  holds it, so that the notebooks read and write the repository by a relative path and their outputs print it so;
- this checkout's root and ``docs/_notebooks`` first on ``PYTHONPATH``, so that the notebooks run this checkout's
  package and find ``_notebook_utils``;
- with ``--mirror``, ``IDTRACK_GRAPH_MIRROR`` set to a folder of released graph files, from which the notebook of graphs
  fetches the released graph (``API.fetch(..., source=...)``) before the graphs are published at their addresses.

A notebook whose cell raises is not written (the error is printed and the exit status is 1); the others are. Before a
notebook is written, the outputs are read for the places of the machine that ran it: the checkout's root before a path
of the package's own files is cut (``<root>/idtrack/...`` is written ``idtrack/...``, the path of the package's files
relative to the checkout), and so are the folders that hold the repository and the mirror; any other occurrence of the checkout's or
the repository's absolute path, of the home folder, of the user's name or of the host's name fails the notebook
(exit status 1), naming the cell. The time every cell took is not recorded, so that a run changes only what the
notebooks print.

A cell that takes hours (building a human graph) runs as it is: run the tool as a job. ``--timeout`` bounds each cell
(default: none).

With ``--check`` nothing is executed: every code cell of each notebook must hold the outputs of one run in order
(execution counts 1, 2, ...), no output may be an error, and no output may hold an absolute path of a home folder
(``HOME_PATH``: ``/home/<name>/``, ``/Users/<name>/`` or ``<drive>:\Users\<name>\``). The words of the
machine that checks (its home folder, user and host) are not used: they say nothing of where the outputs were made, so
the check gives the same verdict wherever it runs. Exit status 0 when every notebook passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import socket
import sys
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "docs" / "_notebooks"
KERNELSPEC = {"display_name": "Python 3", "language": "python", "name": "python3"}


def notebooks(names: Iterable[str], folder: Path = NOTEBOOKS) -> list[Path]:
    """The notebooks to run: those named (a file name, with or without ``.ipynb``, or a path), else every notebook.

    Raises:
        SystemExit: If a named notebook does not exist.
    """
    names = list(names)
    if not names:
        return sorted(p for p in folder.glob("*.ipynb") if not p.name.startswith(("_", ".")))
    found = []
    for name in names:
        path = Path(name)
        if not path.exists():
            path = folder / (name if name.endswith(".ipynb") else f"{name}.ipynb")
        if not path.exists():
            raise SystemExit(f"run_notebooks: no notebook {name!r} (looked in {folder.name})")
        found.append(path.resolve())
    return found


def _texts(output: dict[str, Any]) -> Iterator[str]:
    """Every text of one output: a stream's text, an error's traceback, each text form of a result or display."""
    if output.get("output_type") == "stream":
        yield _joined(output.get("text", ""))
    elif output.get("output_type") == "error":
        yield from (str(line) for line in output.get("traceback", []))
        yield str(output.get("evalue", ""))
    for mime, value in output.get("data", {}).items():
        if mime.startswith("text/") or mime.endswith("json"):
            yield value if isinstance(value, str) else _joined(value) if isinstance(value, list) else json.dumps(value)


def _joined(value: str | list[str]) -> str:
    return value if isinstance(value, str) else "".join(value)


def _replace(output: dict[str, Any], old: str, new: str) -> None:
    """Replace *old* by *new* in every text of one output, in place."""

    def swap(value: Any) -> Any:
        if isinstance(value, str):
            return value.replace(old, new)
        if isinstance(value, list):
            return [swap(item) for item in value]
        return value

    if "text" in output:
        output["text"] = swap(output["text"])
    if "traceback" in output:
        output["traceback"] = swap(output["traceback"])
    for mime, value in output.get("data", {}).items():
        if mime.startswith("text/"):
            output["data"][mime] = swap(value)


#: An absolute path of a home folder in any output: ``/home/<name>/`` (Linux), ``/Users/<name>/`` (macOS) or
#: ``<drive>:\Users\<name>\`` (Windows, its backslashes written once or doubled as in a string's repr).
HOME_PATH = re.compile(r"/home/[^/\s'\"]+/|/Users/[^/\s'\"]+/|[A-Za-z]:\\+Users\\+[^\\\s'\"]+\\+")


def home_paths(notebook: dict[str, Any]) -> list[str]:
    """Where an output holds an absolute path of a home folder: ``cell <n>: <path>`` per cell (the first found)."""
    found = []
    for number, cell in enumerate(notebook.get("cells", []), start=1):
        for text in (text for output in cell.get("outputs", []) for text in _texts(output)):
            match = HOME_PATH.search(text)
            if match:
                found.append(f"cell {number}: a home folder's path {match.group(0)!r}")
                break
    return found


def machine_words(extra: Iterable[str] = ()) -> list[str]:
    """The strings of this machine that no output may hold: the home folder, the user's name, the host's name."""
    words = {str(Path.home()), getpass.getuser(), socket.gethostname(), socket.gethostname().split(".")[0], *extra}
    return sorted((w for w in words if w and len(w) > 2), key=len, reverse=True)


def leaks(notebook: dict[str, Any], words: Iterable[str]) -> list[str]:
    """Where an output holds one of *words*: ``cell <n>: <word>`` per occurrence found (one per cell and word)."""
    found = []
    words = list(words)
    for number, cell in enumerate(notebook.get("cells", []), start=1):
        texts = [text for output in cell.get("outputs", []) for text in _texts(output)]
        for word in words:
            if any(word in text for text in texts):
                found.append(f"cell {number}: {word!r}")
    return found


def problems_of_executed(notebook: dict[str, Any], words: Iterable[str] = ()) -> list[str]:
    """What makes a notebook not a record of one run: a code cell not run in order, an error, a home folder's path.

    With *words* (a run: the places of the machine that runs it, :py:func:`machine_words`), an output that holds one
    of them too.
    """
    found = []
    count = 0
    for number, cell in enumerate(notebook.get("cells", []), start=1):
        if cell.get("cell_type") != "code":
            continue
        count += 1
        if cell.get("execution_count") != count:
            found.append(f"cell {number}: execution count {cell.get('execution_count')}, expected {count}")
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                found.append(f"cell {number}: an error ({output.get('ename')})")
    return found + home_paths(notebook) + leaks(notebook, words)


def execute(
    path: Path, repository: Path, timeout: int | None, mirror: Path | None = None
) -> tuple[dict[str, Any] | None, list[str], float]:
    """Execute one notebook; return it (``None`` if a cell raised), its problems and the seconds it took."""
    import tempfile

    import nbformat
    from jupyter_client.kernelspec import KernelSpecManager
    from jupyter_client.manager import KernelManager
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    notebook = nbformat.read(path, as_version=4)
    notebook.metadata["kernelspec"] = dict(KERNELSPEC)
    env = dict(os.environ)
    env["IDTRACK_REPOSITORY"] = repository.name
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(path.parent), *filter(None, [env.get("PYTHONPATH")])])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if mirror is not None:
        env["IDTRACK_GRAPH_MIRROR"] = str(mirror)
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as kernels:
        # The one kernel this run knows: this interpreter, whatever kernels named "python3" the machine has.
        spec = Path(kernels) / "python3"
        spec.mkdir()
        argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
        (spec / "kernel.json").write_text(json.dumps({**KERNELSPEC, "argv": argv}), encoding="utf-8")
        manager = KernelManager(kernel_name="python3", kernel_spec_manager=KernelSpecManager(kernel_dirs=[kernels]))
        client = NotebookClient(
            notebook,
            km=manager,
            timeout=timeout,
            kernel_name="python3",
            resources={"metadata": {"path": str(repository.parent)}},
            record_timing=False,
        )
        try:
            client.execute(env=env, cwd=str(repository.parent))
        except CellExecutionError as error:
            return None, [str(error).splitlines()[0] if str(error) else type(error).__name__, str(error)], 0.0
    seconds = time.monotonic() - started
    data = json.loads(nbformat.writes(notebook))
    for cell in data["cells"]:
        for output in cell.get("outputs", []):
            _replace(output, str(ROOT / "idtrack") + os.sep, "idtrack" + os.sep)
            _replace(output, str(repository.parent) + os.sep, "")
            if mirror is not None:
                _replace(output, str(mirror.parent) + os.sep, "")
    words = machine_words([str(ROOT), str(repository), str(repository.parent)])
    return data, problems_of_executed(data, words), seconds


def write(data: dict[str, Any], path: Path) -> None:
    """Write a notebook as nbformat writes it (one space of indentation, a final newline)."""
    import nbformat

    nbformat.write(nbformat.from_dict(data), path)


def main(argv: list[str] | None = None) -> int:
    """Run the command line; return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("notebooks", nargs="*", help="notebooks to run (default: every one of docs/_notebooks)")
    parser.add_argument("--repository", help="the repository folder the notebooks read and write (graphs, tables)")
    parser.add_argument("--mirror", help="a folder of released graph files to fetch from (IDTRACK_GRAPH_MIRROR)")
    parser.add_argument("--timeout", type=int, default=None, help="seconds a cell may take (default: no limit)")
    parser.add_argument("--check", action="store_true", help="execute nothing; check the notebooks as written")
    args = parser.parse_args(argv)
    paths = notebooks(args.notebooks)
    failed = 0
    if args.check:
        for path in paths:
            problems = problems_of_executed(json.loads(path.read_text(encoding="utf-8")))
            print(f"{path.name}: {'ok' if not problems else 'NOT A RECORD OF ONE RUN'}")
            for problem in problems:
                print(f"    {problem}")
            failed += bool(problems)
        return 1 if failed else 0
    if not args.repository:
        parser.error("--repository is required to run the notebooks")
    repository = Path(args.repository).resolve()
    if not repository.is_dir():
        parser.error(f"--repository: no folder {args.repository!r}")
    for path in paths:
        mirror = Path(args.mirror).resolve() if args.mirror else None
        data, problems, seconds = execute(path, repository, args.timeout, mirror)
        if data is None:
            print(f"{path.name}: a cell raised; not written\n{problems[1]}", file=sys.stderr)
            failed += 1
            continue
        if problems:
            print(f"{path.name}: not written, an output holds a place of this machine:", file=sys.stderr)
            for problem in problems:
                print(f"    {problem}", file=sys.stderr)
            failed += 1
            continue
        write(data, path)
        print(f"{path.name}: written ({seconds:.0f} s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Run the examples of the documentation on real graphs and write their outputs, which the pages include.

Usage (from the root of the repository, with the package importable)::

    python tools/make_doc_examples.py run --repository <folder of graphs> [--catalogue <file>] [--inputs <folder>]
        [--page <page> ...] [--check]
    python tools/make_doc_examples.py list

An example is a file of ``docs/examples/<page>/``, named ``<NN>_<name>.py`` (Python) or ``<NN>_<name>.sh`` (command
lines, one per line; ``#`` starts a comment line). Its output is the file of the same name with ``.out``, written by
this tool and never by hand; a page shows both with ``literalinclude``, so that what a reader sees is the code that ran
and what it printed. The examples of one page run in the order of their names, in one new process of this
interpreter (the Python examples of a page share their names, as the blocks of a page do) and in one new working
folder (a file one command writes is read by the next): the environment names the repository
(``IDTRACK_REPOSITORY``), so that ``API.open("human")`` and ``idtrack convert human ...`` resolve the graphs it holds
by name, and ``idtrack`` on a command line runs this interpreter's package. A Python example's output is what it
prints; a command line's output is ``$ <command>`` and what the command prints on standard output, then, where it
exits with another status than 0, what it printed on standard error and ``[exit status <n>]``. In an output the
repository's path is written ``idtrack_cache`` (the default repository) and the working folder's ``.``, so that no
path of the machine that ran it is written; an output that still names one fails the run.

Before a release lists its graphs, ``--catalogue`` names the catalogue it will ship (``tools/make_catalogue.py write``
on the graphs of the repository): the examples then read it in place of the shipped one, so that ``API.fetch("human")``
and ``idtrack fetch human`` find the graph the repository holds, as they will after the release (no network: a graph
the repository holds with the catalogue's digest is not downloaded again). Once the shipped catalogue lists the
graphs, the option is left out.

The files the examples read (a 10x feature file, a vocabulary) are named in ``docs/examples/inputs.tsv`` with their
sha256 and where they are published; ``--inputs`` names a folder that holds them under those names. Each is checked
and linked into the working folder of every page; a page whose examples need a file the folder lacks is not run.

``run`` writes every output that differs from the one on disk and prints one line per example; an example that raises,
or a command that names a missing input, fails the run (exit status 1) and writes nothing for its page. ``--check``
writes nothing and fails where an output differs, the lines that state when an output was written (``# written ...``,
``"written": ...``) and the durations a command prints (``1.9 s``) aside. ``list`` prints the examples and the inputs
each page needs.

``README.rst`` is read where no ``literalinclude`` works (on GitHub and PyPI): after the comment line
``.. example: <page>/<name>`` it holds the example's code and its output as two code blocks, which ``run`` writes again
from the files (``--check`` fails where they differ).

The examples run on the graphs of the release the pages state; ``tools/README.md`` says when they are made again.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import subprocess  # noqa: S404 - the tool runs the examples' command lines
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "docs" / "examples"
README = ROOT / "README.rst"
#: The comment line of ``README.rst`` after which an example's code and output stand.
README_MARKER = re.compile(r"^\.\. example: (\S+)$")
INPUTS = EXAMPLES / "inputs.tsv"
KINDS = (".py", ".sh")
#: The environment variable that passes ``--catalogue`` to the processes of a page.
CATALOGUE_VARIABLE = "IDTRACK_DOC_EXAMPLES_CATALOGUE"
#: Lines that state when an output was written, left out of ``--check``.
WRITTEN = re.compile(r'^\s*(# written |"written": )')


def examples(folder: Path = EXAMPLES) -> dict[str, list[Path]]:
    """Return the examples of every page, in the order they run: page to files.

    Args:
        folder: The folder of the examples.

    Returns:
        dict[str, list[Path]]: Each page's examples, sorted by name.
    """
    pages: dict[str, list[Path]] = {}
    for page in sorted(p for p in folder.iterdir() if p.is_dir()):
        files = sorted(p for p in page.iterdir() if p.suffix in KINDS)
        if files:
            pages[page.name] = files
    return pages


def read_inputs(path: Path = INPUTS) -> dict[str, tuple[str, str]]:
    """Return the input files the examples read: name to ``(sha256, where it is published)``.

    Args:
        path: The table of inputs (tab-separated: ``name``, ``sha256``, ``source``).

    Returns:
        dict[str, tuple[str, str]]: The inputs.

    Raises:
        SystemExit: If the table is not of that form.
    """
    if not path.is_file():
        return {}
    inputs: dict[str, tuple[str, str]] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].split("\t") != ["name", "sha256", "source"]:
        raise SystemExit(f"make_doc_examples: {path} must start with the header name, sha256, source")
    for line in lines[1:]:
        if not line.strip():
            continue
        name, sha256, source = line.split("\t")
        if not re.fullmatch(r"[0-9a-f]{64}", sha256) or "/" in name:
            raise SystemExit(f"make_doc_examples: {path}: {line!r} is no input (a file name, a sha256, a source)")
        inputs[name] = (sha256, source)
    return inputs


def needs(files: list[Path], inputs: dict[str, tuple[str, str]]) -> list[str]:
    """Return the inputs a page's examples name, in the order of the table.

    Args:
        files: The page's examples.
        inputs: The table of inputs.

    Returns:
        list[str]: The names of the inputs any of the files contains.
    """
    text = "\n".join(f.read_text(encoding="utf-8") for f in files)
    return [name for name in inputs if re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w-])", text)]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _use_catalogue() -> None:
    """Read the catalogue named by :py:data:`CATALOGUE_VARIABLE` in place of the shipped one, in this process."""
    path = os.environ.get(CATALOGUE_VARIABLE)
    if path:
        from idtrack import catalogue

        listed = catalogue.read_catalogue(path)
        catalogue._shipped = lambda: listed  # type: ignore[assignment] # noqa: SLF001 - the tool's stand-in


def _idtrack(argv: list[str]) -> int:
    """Run the command line of the package in this process, with the catalogue of :py:func:`_use_catalogue`."""
    _use_catalogue()
    from idtrack.__main__ import main

    return main(argv)


def _driver() -> int:
    """Run Python examples in one namespace, in this process: one file named per line of standard input.

    For each file, one line of JSON on standard output: its printed output, or the traceback of what it raised.
    """
    _use_catalogue()
    namespace: dict[str, object] = {"__name__": "__main__"}
    for line in sys.stdin:
        name = line.strip()
        buffer = io.StringIO()
        error = None
        try:
            code = Path(name).read_text(encoding="utf-8")
            with contextlib.redirect_stdout(buffer):
                exec(compile(code, name, "exec"), namespace)  # noqa: S102 - the documentation's own examples
        except Exception:  # noqa: BLE001 - reported to the tool with its traceback
            error = traceback.format_exc()
        sys.stdout.write(json.dumps({"output": buffer.getvalue(), "error": error}) + "\n")
        sys.stdout.flush()
    return 0


def _environment(repository: Path, work: Path, catalogue: Path | None) -> dict[str, str]:
    """The environment of a page's run: the repository, the package of this checkout, ``idtrack`` on the path."""
    shims = work / ".bin"
    shims.mkdir()
    shim = shims / "idtrack"
    tool = Path(__file__).resolve()
    shim.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(tool))} _idtrack "$@"\n', encoding="utf-8"
    )
    shim.chmod(0o755)
    environment = dict(os.environ)
    paths = [str(ROOT), *[p for p in environment.get("PYTHONPATH", "").split(os.pathsep) if p]]
    environment.update(
        {
            "IDTRACK_REPOSITORY": str(repository),
            "PYTHONPATH": os.pathsep.join(dict.fromkeys(paths)),
            "PATH": os.pathsep.join([str(shims), environment.get("PATH", "")]),
            "PYTHONDONTWRITEBYTECODE": "1",
            "COLUMNS": "120",
            "TZ": "UTC",
        }
    )
    environment.pop(CATALOGUE_VARIABLE, None)
    if catalogue is not None:
        environment[CATALOGUE_VARIABLE] = str(catalogue)
    return environment


def _run_commands(path: Path, work: Path, environment: dict[str, str]) -> str:
    """Run the command lines of a ``.sh`` example in the working folder; return the transcript."""
    lines: list[str] = []
    for command in path.read_text(encoding="utf-8").splitlines():
        if not command.strip() or command.lstrip().startswith("#"):
            continue
        done = subprocess.run(  # noqa: S603,S607 - the documentation's own command lines, in bash
            ["bash", "-c", command], cwd=work, env=environment, capture_output=True, text=True, check=False
        )
        lines.append(f"$ {command}")
        lines.extend(done.stdout.rstrip("\n").splitlines())
        if done.returncode != 0:
            lines.extend(done.stderr.rstrip("\n").splitlines())
            lines.append(f"[exit status {done.returncode}]")
    return "\n".join(lines) + "\n"


def run_page(
    files: list[Path],
    repository: Path,
    inputs_folder: Path | None,
    inputs: dict[str, tuple[str, str]],
    catalogue: Path | None = None,
) -> dict[Path, str]:
    """Run one page's examples; return each example's output.

    Args:
        files: The page's examples, in the order they run.
        repository: The folder of graph files the examples name.
        inputs_folder: The folder of the input files, or ``None``.
        inputs: The table of inputs.
        catalogue: A catalogue read in place of the shipped one (``--catalogue``), or ``None``.

    Returns:
        dict[Path, str]: Example to its output.

    Raises:
        RuntimeError: If an input is missing or not the published file, or an example raises.
    """
    outputs: dict[Path, str] = {}
    with tempfile.TemporaryDirectory(prefix="idtrack_examples_") as temporary:
        work = Path(temporary)
        for name in needs(files, inputs):
            source = None if inputs_folder is None else inputs_folder / name
            if source is None or not source.is_file():
                raise RuntimeError(f"the input {name} is not in the inputs folder ({inputs[name][1]})")
            if _sha256(source) != inputs[name][0]:
                raise RuntimeError(f"the input {source} is not the published file (its sha256 differs)")
            (work / name).symlink_to(source.resolve())
        environment = _environment(repository, work, catalogue)
        with tempfile.TemporaryFile(mode="w+") as errors:
            driver = subprocess.Popen(  # noqa: S603 - this tool, on the documentation's own examples
                [sys.executable, str(Path(__file__).resolve()), "_page"],
                cwd=work,
                env=environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errors,
                text=True,
            )
            assert driver.stdin is not None and driver.stdout is not None  # noqa: S101 - set by PIPE
            try:
                for path in files:
                    if path.suffix == ".sh":
                        outputs[path] = _run_commands(path, work, environment)
                        continue
                    driver.stdin.write(f"{path}\n")
                    driver.stdin.flush()
                    answer = driver.stdout.readline()
                    if not answer:
                        errors.seek(0)
                        raise RuntimeError(f"the examples' process ended at {path.name}:\n{errors.read()[-4000:]}")
                    printed = json.loads(answer)
                    if printed["error"] is not None:
                        raise RuntimeError(f"{path.name} raised:\n{printed['error'][-4000:]}")
                    outputs[path] = printed["output"]
                outputs = {path: _neutral(text, repository, work) for path, text in outputs.items()}
            finally:
                driver.stdin.close()
                driver.wait()
    return outputs


def _neutral(text: str, repository: Path, work: Path) -> str:
    """Write the repository's path as ``idtrack_cache`` and the working folder's as ``.``; refuse other local paths."""
    for path, name in ((repository, "idtrack_cache"), (work, "."), (ROOT, ".")):
        for spelling in dict.fromkeys((str(path), os.path.realpath(path))):
            text = text.replace(spelling + os.sep, name + "/").replace(spelling, name)
    home = str(Path.home())
    if any(local in text for local in (home, str(ROOT.parent), tempfile.gettempdir() + os.sep)):
        raise RuntimeError("an output names a path of this machine")
    return text


def _indented(text: str) -> list[str]:
    return [f"    {line}" if line.strip() else "" for line in text.rstrip("\n").splitlines()]


def readme_with_examples(text: str, folder: Path = EXAMPLES) -> str:
    """Return ``README.rst``'s text with the code and the output of each example it names written again from the files.

    After a line ``.. example: <page>/<name>``, the next two code blocks (``python`` and ``text``; for a command-line
    example one ``console`` block) are replaced by the example's file and its output.

    Args:
        text: The text of ``README.rst``.
        folder: The folder of the examples.

    Returns:
        str: The text, with the blocks of every example written from its files.

    Raises:
        SystemExit: If a marker names no example, or is not followed by its code blocks.
    """
    lines = text.splitlines()
    out: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        out.append(line)
        index += 1
        marker = README_MARKER.match(line)
        if marker is None:
            continue
        matches = sorted((folder / marker.group(1)).parent.glob(Path(marker.group(1)).name + ".*"))
        example = next((m for m in matches if m.suffix in KINDS), None)
        if example is None:
            raise SystemExit(f"make_doc_examples: README.rst names {marker.group(1)}, which is no example")
        output = example.with_suffix(".out")
        output_text = output.read_text(encoding="utf-8") if output.is_file() else ""
        blocks = (
            [("python", example.read_text(encoding="utf-8")), ("text", output_text)]
            if example.suffix == ".py"
            else [("console", output_text)]
        )
        for _ in blocks:  # skip the blocks written before
            while index < len(lines) and not lines[index].startswith(".. code-block::"):
                if lines[index].strip():
                    raise SystemExit(f"make_doc_examples: README.rst has no code block after {line!r}")
                index += 1
            index += 1
            while index < len(lines) and (not lines[index].strip() or lines[index].startswith(" ")):
                index += 1
        for language, body in blocks:
            out += ["", f".. code-block:: {language}", "", *_indented(body)]
        out.append("")
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


#: A duration a command prints (``idtrack fetch``: ``1.9 s``), compared as ``<seconds>`` by ``--check``.
SECONDS = re.compile(r"\b[0-9]+(?:\.[0-9]+)? s\b")


def _comparable(text: str) -> list[str]:
    return [SECONDS.sub("<seconds>", line) for line in text.splitlines() if not WRITTEN.match(line)]


def main(argv: list[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: The arguments; ``None``: ``sys.argv[1:]``.

    Returns:
        int: The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the examples and write their outputs")
    run.add_argument("--repository", required=True, help="the folder of the graph files the examples name")
    run.add_argument("--catalogue", help="the catalogue the release will ship, read in place of the shipped one")
    run.add_argument("--inputs", help="the folder of the files of docs/examples/inputs.tsv")
    run.add_argument("--page", action="append", help="a page's folder of docs/examples (repeated); default: all")
    run.add_argument("--check", action="store_true", help="write nothing; fail where an output differs")
    run.add_argument("--examples", default=str(EXAMPLES), help=argparse.SUPPRESS)
    listing = commands.add_parser("list", help="list the examples and the inputs of each page")
    listing.add_argument("--examples", default=str(EXAMPLES), help=argparse.SUPPRESS)
    commands.add_parser("_page", help=argparse.SUPPRESS)
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["_idtrack"]:
        return _idtrack(argv[1:])
    arguments = parser.parse_args(argv)
    if arguments.command == "_page":
        return _driver()
    folder = Path(arguments.examples)
    inputs = read_inputs(folder / "inputs.tsv")
    pages = examples(folder)
    if arguments.command == "list":
        for page, files in pages.items():
            print(f"{page}: {', '.join(f.name for f in files)}; inputs: {', '.join(needs(files, inputs)) or 'none'}")
        return 0
    unknown = sorted(set(arguments.page or ()) - set(pages))
    if unknown:
        raise SystemExit(f"make_doc_examples: no examples of the page(s) {unknown}; pages: {sorted(pages)}")
    repository = Path(arguments.repository).resolve()
    inputs_folder = None if arguments.inputs is None else Path(arguments.inputs).resolve()
    catalogue = None if arguments.catalogue is None else Path(arguments.catalogue).resolve()
    failed = 0
    for page, files in pages.items():
        if arguments.page and page not in arguments.page:
            continue
        try:
            outputs = run_page(files, repository, inputs_folder, inputs, catalogue)
        except RuntimeError as error:
            failed += 1
            print(f"{page}: FAILED: {error}")
            continue
        for path, output in outputs.items():
            out = path.with_suffix(".out")
            before = out.read_text(encoding="utf-8") if out.is_file() else None
            same = before is not None and _comparable(before) == _comparable(output)
            if arguments.check:
                failed += not same
                print(f"{page}/{path.name}: {'same' if same else 'DIFFERS'}")
            else:
                if before != output:
                    out.write_text(output, encoding="utf-8")
                print(f"{page}/{path.name}: {'same' if same else 'written'}")
    if folder == EXAMPLES and README.is_file():
        text = README.read_text(encoding="utf-8")
        made = readme_with_examples(text, folder)
        if arguments.check:
            failed += made != text
            print(f"README.rst: {'same' if made == text else 'DIFFERS'}")
        elif made != text:
            README.write_text(made, encoding="utf-8")
            print("README.rst: written")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

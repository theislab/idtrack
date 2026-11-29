"""The name in every text a person reads: IDTrack in prose, ``idtrack`` only where it is code.

Read: every string constant and docstring of the package (with :py:mod:`ast`) and every ``#:`` comment of it; the
docstrings of ``tools/``; the prose of ``README.rst``, of every page of ``docs/``, of the tutorial notebooks (their
Markdown cells, the comments of their code cells and every text their code cells print or show), of ``SETUP.md`` and of
``tools/README.md``; the titles of the workflows, their jobs and their steps (every ``name:`` of
``.github/workflows``). A use of the name in lower case (or as ``Idtrack``)
that is not code fails, with its file, line and text.

Code is defined once, by these rules:

* a code span: an RST literal, the target of an RST role (its title, before ``<target>``, is prose), Markdown's
  backticks, backticks inside the package's own messages;
* a literal or code block (RST's ``::`` and code directives, a doctest, a Markdown fence), a directive's argument, a
  comment of RST (it is not shown);
* an address or a path, and the name joined to another by ``.`` ``-`` ``_`` ``/`` ``[`` ``:`` or ``@``
  (``idtrack.API``, ``idtrack-web``, ``idtrack_cache``, ``idtrack[harmonize]``);
* a command line of an example: a line of a console block, or an indented line of a help text or of a printed snippet
  that starts with the program's name (as a string of the snippet, in quotes, too);
* the program's own name in what the command prints: a line that starts with the name and a version (``--version``),
  or with the name and a colon (the prefix of an error); argparse's usage is a code block in the pages;
* a string constant of the package without white space: a name, a key or a path, never a sentence.
"""

from __future__ import annotations

import ast
import io
import json
import re
import tokenize
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import pytest

import idtrack

PACKAGE = Path(idtrack.__file__).resolve().parent
REPOSITORY = Path(__file__).resolve().parents[2]
# The test of an installed wheel copies the tests without the rest of the repository (.github/scripts/test_wheel.sh).
needs_repository = pytest.mark.skipif(
    not (REPOSITORY / "docs" / "conf.py").is_file(), reason="the repository's documents are not beside the tests"
)

#: The name as a word of prose: not inside a word, and not joined to another name by ``. - _ / [ :`` or ``@`` (a dot
#: or a colon after it joins only when a word follows: ``idtrack.API``, but not the end of a sentence).
BARE = re.compile(r"(?<![\w.\-/:@])[Ii]dtrack(?![\w\-/\[@])(?![.:]\w)")
ADDRESS = re.compile(r"\b(?:https?|ftp)://\S+|\bwww\.\S+")
#: The program's own name in what the command prints: its name and a version, or its name and a colon, opening a line.
PROGRAM = re.compile(r"^idtrack(?: (?:\d|\{[^}]*version[^}]*\})|:)", re.MULTILINE)
#: A command line of a help text's example or of a printed snippet: an indented line that starts with the program's
#: name, or with a quote and the name (the command as a string of the snippet).
COMMAND_LINE = re.compile(r"^[ \t]+(?:\$ )?['\"]?idtrack\b.*$", re.MULTILINE)
#: A line of a code cell that IPython reads, not Python: a magic (``%load_ext``, ``%%collapse``) or a shell command.
IPYTHON_LINE = re.compile(r"^[ \t]*[%!].*$", re.MULTILINE)
#: A tag of an HTML output (within one line).
HTML_TAG = re.compile(r"<[^>\n]*>")

#: The title of a workflow, of a job or of a step, as GitHub shows it: the value of a ``name:`` key.
WORKFLOW_NAME = re.compile(r"^\s*(?:- )?name:\s*(.+?)\s*$")

# RST: what is code within a line of prose. The title of a role or of a link (before ``<target>``) stays prose.
RST_LITERAL = re.compile(r"``(?:(?!``).)+?``", re.DOTALL)
RST_ROLE = re.compile(r"(:[\w:+.-]+:)`((?:[^`\\]|\\.)*)`")
RST_LINK = re.compile(r"`((?:[^`<\\]|\\.)*)(<[^`>]*>)`__?")
RST_REFERENCE = re.compile(r"`([^`]*)`__?")
RST_INTERPRETED = re.compile(r"`[^`]*`")
RST_DIRECTIVE = re.compile(r"^(\s*)\.\.\s+(?:\|[^|]+\|\s+)?([\w:.-]+)::(.*)$")
RST_TARGET = re.compile(r"^(\s*)\.\.\s+_")
RST_COMMENT = re.compile(r"^(\s*)\.\.(?:\s|$)")
RST_OPTION = re.compile(r"^(\s*):[\w -]+:")
#: Directives whose body is code, or is not shown as text.
RST_CODE_DIRECTIVES = frozenset(
    "code-block code sourcecode highlight literalinclude parsed-literal doctest testcode testoutput math raw "
    "csv-table".split()
)
# Markdown: a fence (indented in a list too), a code span, a link's target or a reference's definition, an HTML tag.
MARKDOWN_FENCE = re.compile(r"^[ \t]*(```+|~~~+)[\s\S]*?^[ \t]*\1[^\n]*$", re.MULTILINE)
MARKDOWN_CODE = re.compile(r"(`+)[\s\S]*?\1")
MARKDOWN_TARGET = re.compile(r"\]\([^)\n]*\)|^[ \t]*\[[^\]\n]+\]:.*$|<[A-Za-z/!][^>\n]*>", re.MULTILINE)


class Bare(NamedTuple):
    """One prose use of the lower-case name."""

    kind: str
    file: str
    line: int
    text: str


def _blank(match: re.Match[str] | str) -> str:
    """Blank a match out, keeping its line breaks, so that line numbers stay."""
    text = match if isinstance(match, str) else match.group(0)
    return re.sub(r"[^\n]", " ", text)


def _bare_lines(prose: str, original: str) -> Iterator[tuple[int, str]]:
    """Yield the line (from 0) and the original line's text of each bare name of a text whose code is blanked."""
    lines = original.split("\n")
    for match in BARE.finditer(ADDRESS.sub(_blank, prose)):
        line = prose.count("\n", 0, match.start())
        yield line, lines[line].strip()


def _rst_inline(text: str) -> str:
    """Blank the code of RST's inline markup: literals, roles' targets, links' targets, interpreted text."""
    text = RST_LITERAL.sub(_blank, text)

    def role(match: re.Match[str]) -> str:
        content = match.group(2)
        titled = re.fullmatch(r"((?:[^<\\]|\\.)*?)(\s*<[^>]*>)", content, re.DOTALL)
        if titled and titled.group(1).strip():
            return _blank(match.group(1) + "`") + titled.group(1) + _blank(titled.group(2) + "`")
        return _blank(match)

    text = RST_ROLE.sub(role, text)
    text = RST_LINK.sub(lambda m: " " + m.group(1) + _blank(m.group(0)[len(m.group(1)) + 1 :]), text)
    text = RST_REFERENCE.sub(lambda m: " " + m.group(1) + _blank(m.group(0)[len(m.group(1)) + 1 :]), text)
    return RST_INTERPRETED.sub(_blank, text)


def rst_prose(text: str) -> str:
    """Return an RST text with its code blanked out: blocks, directives' arguments and code bodies, comments, inline."""
    lines = text.split("\n")
    out: list[str] = []
    code_above: int | None = None  # the indentation a code body must exceed; None outside one
    literal_next, literal_indent = False, 0
    doctest = False
    for line in lines:
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if code_above is not None:
            if not stripped or indent > code_above:
                out.append(_blank(line))
                continue
            code_above = None
        if doctest:
            if stripped:
                out.append(_blank(line))
                continue
            doctest = False
        if literal_next and stripped:
            literal_next = False
            if indent > literal_indent:
                code_above = literal_indent
                out.append(_blank(line))
                continue
        directive = RST_DIRECTIVE.match(line)
        if directive:
            name = directive.group(2)
            out.append(line[: len(line) - len(directive.group(3))] + _blank(directive.group(3)))
            if name in RST_CODE_DIRECTIVES:
                code_above = indent
            continue
        if RST_TARGET.match(line) or RST_COMMENT.match(line):
            out.append(_blank(line))
            code_above = indent
            continue
        if stripped.startswith(">>>"):
            doctest = True
            out.append(_blank(line))
            continue
        option = RST_OPTION.match(line)
        if option:
            line = _blank(option.group(0)) + line[option.end() :]
        if stripped.endswith("::"):
            literal_next, literal_indent = True, indent
        out.append(line)
    return _rst_inline("\n".join(out))


def markdown_prose(text: str) -> str:
    """Return a Markdown text with its code blanked out: fences, code spans, links' targets, tags."""
    text = MARKDOWN_FENCE.sub(_blank, text)
    text = MARKDOWN_CODE.sub(_blank, text)
    return MARKDOWN_TARGET.sub(_blank, text)


def message_prose(text: str) -> str:
    """Return a string of the package with its code blanked out: backticks, command lines, the program's name."""
    if not re.search(r"\s", text):
        return _blank(text)  # a name, a key or a path
    text = re.sub(r"`+[^`]*`+", _blank, text)
    text = COMMAND_LINE.sub(_blank, text)
    return PROGRAM.sub(_blank, text)


def _string_text(node: ast.expr) -> str | None:
    """The text of a string constant or an f-string (each replacement field written as ``{<its expression>}``)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append(str(value.value))
            else:
                assert isinstance(value, ast.FormattedValue)
                parts.append("{" + ast.unparse(value.value) + "}")
        return "".join(parts)
    return None


def python_texts(path: Path, *, messages: bool, comments: bool) -> Iterator[tuple[str, int, str, str]]:
    """Yield ``(kind, first line, text, prose)`` of a Python file's docstrings, strings and ``#:`` comments.

    A string that stands alone as a statement is documentation (a docstring; Sphinx reads one after an assignment as
    well), read as RST; every other string constant is a text the package returns or prints.
    """
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    documentation: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            documentation.add(id(node.value))
            text = node.value.value
            yield "docstring", node.value.lineno, text, rst_prose(text)
    if messages:
        inside: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr):
                inside |= {id(value) for value in node.values}
        for node in ast.walk(tree):
            if id(node) in documentation or id(node) in inside or not isinstance(node, ast.expr):
                continue
            string = _string_text(node)
            if string is not None:
                yield "message", node.lineno, string, message_prose(string)
    if comments:
        block: list[str] = []
        start = 0
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT and token.string.startswith("#:"):
                if not block:
                    start = token.start[0]
                block.append(token.string[2:])
            elif token.type not in (tokenize.NL, tokenize.NEWLINE) or not block:
                if block:
                    text = "\n".join(block)
                    yield "comment", start, text, rst_prose(text)
                    block = []
        if block:
            text = "\n".join(block)
            yield "comment", start, text, rst_prose(text)


def code_cell_comments(source: str) -> Iterator[tuple[int, str]]:
    """Yield ``(line from 0, text)`` of each comment of a notebook's code cell (IPython's own lines left out)."""
    for token in tokenize.generate_tokens(io.StringIO(IPYTHON_LINE.sub("", source)).readline):
        if token.type == tokenize.COMMENT:
            yield token.start[0] - 1, token.string


def cell_outputs(cell: dict) -> Iterator[tuple[str, str]]:
    """Yield ``(kind, text)`` of every text a code cell printed or showed: its streams and its text and HTML data."""
    for output in cell.get("outputs", []):
        if output.get("output_type") == "stream":
            yield "notebook output", "".join(output["text"])
        for mime, data in output.get("data", {}).items():
            text = "".join(data) if isinstance(data, list) else str(data)
            if mime == "text/html":
                yield "notebook output", HTML_TAG.sub("", text)  # a tag is not shown; removed, it indents no line
            elif mime.startswith("text/"):
                yield "notebook output", text
        if output.get("output_type") == "error":
            yield "notebook output", f"{output.get('ename', '')}: {output.get('evalue', '')}"


def notebook_bare(path: Path) -> list[Bare]:
    """Every prose use of the lower-case name in a notebook: its Markdown, its code cells' comments and outputs."""
    found: list[Bare] = []
    for number, cell in enumerate(json.loads(path.read_text(encoding="utf-8"))["cells"]):
        text = "".join(cell["source"])
        file = f"{path.relative_to(REPOSITORY)} cell {number}"
        if cell["cell_type"] == "markdown":
            found += _found("notebook", file, 1, text, markdown_prose(text))
        if cell["cell_type"] != "code":
            continue
        for line, comment in code_cell_comments(text):
            found += _found("notebook comment", file, line + 1, comment, markdown_prose(comment))
        for kind, output in cell_outputs(cell):
            found += _found(kind, file, 1, output, message_prose(output))
    return found


def _found(kind: str, file: str, first: int, text: str, prose: str) -> list[Bare]:
    """The bare names of one text, by the line of the file they are on."""
    return [Bare(kind, file, first + line, line_text) for line, line_text in _bare_lines(prose, text)]


def package_bare() -> list[Bare]:
    """Every prose use of the lower-case name in the package's strings, docstrings and ``#:`` comments."""
    found: list[Bare] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        file = str(path.relative_to(PACKAGE.parent))
        for kind, first, text, prose in python_texts(path, messages=True, comments=True):
            found += _found(kind, file, first, text, prose)
    return found


def document_bare() -> list[Bare]:
    """Every prose use of the lower-case name in the repository's documents and the docstrings of its tools."""
    found: list[Bare] = []
    for path in sorted((REPOSITORY / "tools").glob("*.py")):
        for kind, first, text, prose in python_texts(path, messages=False, comments=True):
            found += _found(f"tools {kind}", str(path.relative_to(REPOSITORY)), first, text, prose)
    pages = [REPOSITORY / "README.rst", *sorted((REPOSITORY / "docs").rglob("*.rst"))]
    for path in pages:
        if "_build" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        kind = "readme" if path.name == "README.rst" else "page"
        found += _found(kind, str(path.relative_to(REPOSITORY)), 1, text, rst_prose(text))
    for path in (REPOSITORY / "SETUP.md", REPOSITORY / "tools" / "README.md"):
        text = path.read_text(encoding="utf-8")
        found += _found("markdown", str(path.relative_to(REPOSITORY)), 1, text, markdown_prose(text))
    for path in sorted((REPOSITORY / "docs" / "_notebooks").glob("*.ipynb")):
        found += notebook_bare(path)
    for path in sorted((REPOSITORY / ".github" / "workflows").glob("*.yml")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            title = WORKFLOW_NAME.match(line)
            if title:
                text = title.group(1)
                found += _found("workflow", str(path.relative_to(REPOSITORY)), number, text, markdown_prose(text))
    return found


def _report(found: list[Bare]) -> str:
    """The bare names, one per line, then their count by kind of text."""
    lines = [f"{b.file}:{b.line}: [{b.kind}] {b.text}" for b in found]
    counts = Counter(b.kind for b in found)
    return "\n".join([*lines, "by kind: " + ", ".join(f"{k} {n}" for k, n in sorted(counts.items()))])


def test_the_package_writes_idtrack_in_prose() -> None:
    """The package's messages, help texts, docstrings and ``#:`` comments write IDTrack in prose."""
    found = package_bare()
    assert not found, "\n" + _report(found)


@needs_repository
def test_the_documents_write_idtrack_in_prose() -> None:
    """The README, the pages, the notebooks, the guides, the tools and the workflows' titles write IDTrack in prose."""
    found = document_bare()
    assert not found, "\n" + _report(found)


@pytest.mark.parametrize(
    ("text", "kind", "bare"),
    [
        ("idtrack converts identifiers.", "message", 1),
        ("Run `idtrack build` first; see ``idtrack.API``.", "message", 0),
        ("idtrack 0.1.3", "message", 0),
        ("idtrack {__version__}\ndocumentation: https://idtrack.readthedocs.io/", "message", 0),
        ("built by: idtrack {version} (commit x)", "message", 1),
        ("idtrack: error: no identifiers", "message", 0),
        ("examples:\n  idtrack build human 115", "message", 0),
        ("rule:\n    shell:\n        'idtrack build human 115'\nas idtrack builds it", "message", 1),
        ("idtrack_cache", "message", 0),
        ("pip install idtrack[harmonize] or idtrack-web, idtrack/ and @idtrack", "message", 0),
        ("The name is idtrack. And idtrack's graph.", "message", 2),
        ("Idtrack reads it; IdtrackError is raised.", "message", 1),
        ("See :py:class:`idtrack.API` and :doc:`how idtrack answers <concepts>`.", "rst", 1),
        ("`the idtrack page <https://idtrack.readthedocs.io/>`_", "rst", 1),
        ("Example::\n\n    idtrack convert x\n\nidtrack again", "rst", 1),
        (".. code-block:: console\n\n    $ idtrack info\n\nThen", "rst", 0),
        (".. automodule:: idtrack\n   :caption: Using idtrack", "rst", 1),
        (".. a comment about idtrack\n   still the comment", "rst", 0),
        (">>> import idtrack\n>>> idtrack.API\n\nidtrack", "rst", 1),
        ("[idtrack](https://x/idtrack) and `idtrack`\n```\nidtrack\n```\n<a href='idtrack'>", "markdown", 1),
    ],
)
def test_what_is_code(text: str, kind: str, bare: int) -> None:
    """The definition of code, on one example of each of its rules and of prose beside them."""
    prose = {"message": message_prose, "rst": rst_prose, "markdown": markdown_prose}[kind](text)
    assert len(list(_bare_lines(prose, text))) == bare


def test_what_a_notebook_shows_is_read() -> None:
    """A code cell's comments and every text it printed or showed are prose; IPython's lines and HTML tags are code."""
    cell: dict[str, Any] = {
        "cell_type": "code",
        "source": ["%%collapse Click to show idtrack's log\n", "import idtrack  # the idtrack way\n", "x = 1\n"],
        "outputs": [
            {"output_type": "stream", "name": "stdout", "text": ["idtrack version: 0.1.3\n", "INFO:idtrack.api: ok\n"]},
            {"output_type": "display_data", "data": {"text/html": ['<pre class="idtrack-x">idtrack said</pre>']}},
            {"output_type": "execute_result", "data": {"text/plain": ["'shipped with idtrack'"]}},
        ],
    }
    comments = list(code_cell_comments("".join(cell["source"])))
    assert comments == [(1, "# the idtrack way")]
    shown = [len(list(_bare_lines(message_prose(text), text))) for _kind, text in cell_outputs(cell)]
    assert shown == [1, 1, 1]

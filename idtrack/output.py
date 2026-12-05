"""The outputs of a conversion table: its standard columns, its provenance, and the files it is written to.

Every table IDTrack writes from a batch (:py:class:`idtrack.results.ConversionTable`) has the standard columns of
:py:data:`idtrack.results.STANDARD_COLUMNS`, in their order, and carries its :py:class:`idtrack.results.Provenance`
(the package's version, the graph's organism, releases, format and content digest, the command, the options that change
an answer, the time):

- **TSV** (:py:func:`to_tsv`): comment lines first (:py:func:`header_lines`), then a header line and one line per
  result, tab-separated; :py:func:`read_tsv` reads both back;
- **JSON** (:py:func:`to_json`): ``{"provenance": ..., "results": [...]}``, every result whole
  (``ConversionResult.to_dict()``, with its candidates and notes); :py:func:`read_json` reads
  back an equal table;
- **xlsx** (:py:func:`to_xlsx`): a workbook whose first sheet holds the standard columns as text cells (a spreadsheet
  never reads a symbol such as ``MARCHF1`` or ``SEPT7`` as a date) and whose second sheet, ``provenance``, holds the
  provenance; written with the standard library alone;
- **a pandas DataFrame** (:py:func:`to_frame`).

What each column holds (``gene`` is always the gene; ``target`` is empty where the gene has no id in the database asked,
never a gene id standing in) is :py:data:`idtrack.results.STANDARD_COLUMNS`. The column ``symbol`` is the organism's
name authority's symbol of each gene at the target release (:py:data:`idtrack.organisms.SYMBOL_DATABASES`, the first
database that gives the gene a symbol there), which the graph knows and the table does not: it is given as
``symbols`` (:py:func:`authority_symbols`), or, where none are given, read through the table's
:py:attr:`~idtrack.results.ConversionTable.symbols_from`, which a table made by :py:meth:`idtrack.API.convert_many`
carries; a table read back from a file, or made of results alone, leaves it empty.

The writers read the table alone: no graph, no network.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import re
import zipfile
from collections.abc import Iterator, Mapping
from typing import IO, TYPE_CHECKING, Any

from idtrack.errors import IntegrityError
from idtrack.results import STANDARD_COLUMNS, ConversionResult, ConversionTable, Provenance, check_strategy

if TYPE_CHECKING:
    import pandas as pd

    from idtrack.api import API

#: The columns of a table, in order (the keys of :py:data:`idtrack.results.STANDARD_COLUMNS`).
COLUMNS: tuple[str, ...] = tuple(STANDARD_COLUMNS)

#: What joins several values in one cell: genes or targets of a tie, note codes.
SEPARATOR = ";"

_GRAPH_LINE = re.compile(
    r"^(?P<organism>\S+) (?P<first>[0-9]+)-(?P<snapshot>[0-9]+) format (?P<format>\S+) digest (?P<digest>\S+)$"
)


def _genes_and_targets(result: ConversionResult, strategy: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    view = result.view(strategy)
    genes = tuple(dict.fromkeys(c.gene for c in view))
    targets = () if result.no_target else tuple(dict.fromkeys(c.target for c in view))
    return genes, targets


def _note(result: ConversionResult) -> str:
    """Return the text of the first warning of a result, or of its first fact; empty without a note."""
    for note in result.notes:
        if note.tone == "warning":
            return note.text
    return result.notes[0].text if result.notes else ""


def row(result: ConversionResult, symbols: Mapping[str, str] | None = None, strategy: str = "best") -> dict[str, Any]:
    """Return the standard columns of one result.

    Args:
        result: The result.
        symbols: The authority's symbol of each gene at the target release (:py:func:`authority_symbols`).
        strategy: ``"best"`` (the best answer's genes and targets) or ``"all"`` (every candidate's, the answer's first).

    Returns:
        dict[str, Any]: Column to value: text (empty where there is none), and for ``candidates`` an integer.

    Raises:
        idtrack.errors.InvalidArgumentError: For a *strategy* other than ``"best"`` or ``"all"``.
    """
    genes, targets = _genes_and_targets(result, strategy)
    symbol = ""
    if symbols and genes:
        found = [symbols.get(gene, "") for gene in genes]
        symbol = SEPARATOR.join(found) if any(found) else ""
    return {
        "query": result.query_id,
        "read_as": result.graph_id or "",
        "match": result.match or "",
        "read_at": "" if result.read_at is None else str(result.read_at),
        "status": result.status,
        "gene": SEPARATOR.join(genes),
        "target": SEPARATOR.join(targets),
        "symbol": symbol,
        "route": result.route or "",
        "change": result.change or "",
        "class": result.answer_class or "",
        "record_answer": SEPARATOR.join(result.record_answer or ()),
        "candidates": len(result.candidates),
        "notes": SEPARATOR.join(result.note_codes()),
        "note": _note(result),
    }


def rows(
    table: ConversionTable, symbols: Mapping[str, str] | None = None, strategy: str = "best"
) -> Iterator[dict[str, Any]]:
    """Yield the standard columns of every result of a table, in order (:py:func:`row`).

    ``symbols`` ``None`` reads the symbols through the table's
    :py:attr:`~idtrack.results.ConversionTable.symbols_from` where it has one (the column stays empty where not).

    Args:
        table: The table.
        symbols: See :py:func:`row`; ``None``: the table's own, as above.
        strategy: See :py:func:`row`.

    Yields:
        dict[str, Any]: The columns of one result.

    Raises:
        idtrack.errors.InvalidArgumentError: For a *strategy* other than ``"best"`` or ``"all"``.
    """
    strategy = check_strategy(strategy)
    if symbols is None and table.symbols_from is not None:
        symbols = table.symbols_from(table, strategy)
    for result in table:
        yield row(result, symbols, strategy)


def authority_symbols(api: API, table: ConversionTable, strategy: str = "best") -> dict[str, str]:
    """Return the name authority's symbol of every gene a table answers, at its result's target release.

    The symbol is the gene's name in the first of the organism's symbol databases
    (:py:data:`idtrack.organisms.SYMBOL_DATABASES`) that gives the gene one at the target release (not a synonym);
    several, joined by ``,``, where that database gives several; a gene without one has none.

    Args:
        api: The API whose graph made the table.
        table: The table.
        strategy: The genes of the best answers (``"best"``) or of every candidate (``"all"``).

    Returns:
        dict[str, str]: Gene to symbol, for the genes that have one.

    Raises:
        idtrack.errors.InvalidArgumentError: For a *strategy* other than ``"best"`` or ``"all"``.
    """
    from idtrack import organisms

    strategy = check_strategy(strategy)
    databases = organisms.SYMBOL_DATABASES.get(api.graph.organism or "", ())
    wanted: dict[tuple[str, int], None] = {}
    for result in table:
        for gene in _genes_and_targets(result, strategy)[0]:
            wanted[(gene, result.to_release)] = None
    symbols: dict[str, str] = {}
    for gene, release in wanted:
        by_database: dict[str, list[str]] = {}
        for name in api.graph.names_of(gene, release):
            if not name.synonym and name.database in databases:
                by_database.setdefault(name.database, []).append(name.name)
        for database in databases:
            if by_database.get(database):
                symbols[gene] = ",".join(sorted(set(by_database[database])))
                break
    return symbols


def to_frame(table: ConversionTable, symbols: Mapping[str, str] | None = None, strategy: str = "best") -> pd.DataFrame:
    """Return a table's standard columns as a pandas DataFrame (text, ``candidates`` an integer).

    Args:
        table: The table.
        symbols: See :py:func:`rows`.
        strategy: See :py:func:`row`.

    Returns:
        pandas.DataFrame: One row per result, the columns of :py:data:`COLUMNS`.

    Raises:
        idtrack.errors.InvalidArgumentError: For a *strategy* other than ``"best"`` or ``"all"``.
    """
    import pandas as pd

    frame = pd.DataFrame(list(rows(table, symbols, strategy)), columns=list(COLUMNS))
    return frame.astype({column: ("int64" if column == "candidates" else "str") for column in COLUMNS})


def header_lines(provenance: Provenance | None) -> list[str]:
    """Return the provenance as the comment lines that start a TSV file (without their line ends).

    ``# IDTrack <version>``; ``# graph <organism> <first>-<snapshot> format <format> digest <digest>`` (``none`` for a
    graph made in memory); ``# command <command line>`` where a command made the output; ``# options <JSON>`` (the
    options that change an answer); ``# written <UTC time>``. Nothing without a provenance.

    Args:
        provenance: The provenance, or ``None``.

    Returns:
        list[str]: The lines.
    """
    if provenance is None:
        return []
    lines = [
        f"# IDTrack {provenance.package_version}",
        f"# graph {provenance.organism} {provenance.first_release}-{provenance.snapshot_release} format "
        f"{'none' if provenance.graph_format is None else provenance.graph_format} digest "
        f"{provenance.graph_digest or 'none'}",
    ]
    if provenance.command is not None:
        lines.append(f"# command {provenance.command}")
    lines.append(f"# options {json.dumps(provenance.options, sort_keys=True, allow_nan=False)}")
    lines.append(f"# written {provenance.written}")
    return lines


def read_header(lines: list[str]) -> Provenance | None:
    """Read the provenance back from the comment lines of :py:func:`header_lines` (``None`` without any).

    Args:
        lines: The comment lines, without their line ends.

    Returns:
        Provenance | None: The provenance.

    Raises:
        idtrack.errors.IntegrityError: If the lines are not a provenance header.
    """
    if not lines:
        return None
    fields: dict[str, str] = {}
    for line in lines:
        key, _, value = line[2:].partition(" ")
        fields[key] = value
    try:
        graph = _GRAPH_LINE.match(fields["graph"])
        if graph is None:
            raise ValueError(f"the graph line {fields['graph']!r}")
        return Provenance(
            package_version=fields["IDTrack"],
            graph_digest=None if graph["digest"] == "none" else graph["digest"],
            organism=graph["organism"],
            first_release=int(graph["first"]),
            snapshot_release=int(graph["snapshot"]),
            graph_format=None if graph["format"] == "none" else int(graph["format"]),
            options=json.loads(fields["options"]),
            command=fields.get("command"),
            written=fields["written"],
        )
    except (KeyError, ValueError) as error:
        raise IntegrityError(f"The comment lines are not the provenance of an IDTrack table: {error}.") from error


def _special(path: str) -> bool:
    """Return ``True`` for a path that exists and is no regular file (``/dev/null``, a pipe): written in place."""
    return os.path.exists(path) and not os.path.isfile(path)


@contextlib.contextmanager
def _binary(target: str) -> Iterator[str]:
    """Give the path to write a file to: a temporary name renamed over a regular file, the path itself otherwise."""
    if _special(target):
        yield target
        return
    from idtrack import _atomic

    with _atomic.replacing(target) as temporary:
        yield temporary


@contextlib.contextmanager
def _text(target: str | IO[str]) -> Iterator[IO[str]]:
    if isinstance(target, str):
        with _binary(target) as path, open(path, "w", encoding="utf-8", newline="") as handle:
            yield handle
    else:
        yield target


def to_tsv(
    table: ConversionTable,
    target: str | IO[str],
    symbols: Mapping[str, str] | None = None,
    strategy: str = "best",
) -> None:
    """Write a table as TSV: the provenance's comment lines, the header, one line per result.

    Args:
        table: The table.
        target: A file path (a regular file is written under a temporary name and renamed when complete), or an
            open text handle (standard output).
        symbols: See :py:func:`rows`.
        strategy: See :py:func:`row`.

    Raises:
        idtrack.errors.InvalidArgumentError: For a *strategy* other than ``"best"`` or ``"all"``.
    """
    with _text(target) as handle:
        for line in header_lines(table.provenance):
            handle.write(line + "\n")
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows(table, symbols, strategy))


def read_tsv(source: str) -> tuple[pd.DataFrame, Provenance | None]:
    """Read a TSV file of :py:func:`to_tsv` back: its columns as :py:func:`to_frame` gives them, and its provenance.

    Args:
        source: The file.

    Returns:
        tuple[pandas.DataFrame, Provenance | None]: The rows and the provenance (``None`` for a file without comment
        lines).

    Raises:
        idtrack.errors.IntegrityError: If the file's comment lines are not a provenance header.
    """
    import pandas as pd

    with open(source, encoding="utf-8", newline="") as handle:
        text = handle.read()
    lines = text.split("\n")
    comments = []
    while lines and lines[0].startswith("# "):
        comments.append(lines.pop(0))
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter="\t")
    frame = pd.DataFrame(list(reader), columns=list(COLUMNS))
    frame = frame.astype({column: ("int64" if column == "candidates" else "str") for column in COLUMNS})
    return frame, read_header(comments)


def to_json(table: ConversionTable, target: str | IO[str]) -> None:
    """Write a table as JSON: ``{"provenance": ..., "results": [...]}``, every result whole.

    Args:
        table: The table.
        target: A file path, or an open text handle.
    """
    document = {
        "provenance": None if table.provenance is None else table.provenance.to_dict(),
        "results": [result.to_dict() for result in table],
    }
    with _text(target) as handle:
        json.dump(document, handle, indent=1, allow_nan=False)
        handle.write("\n")


def read_json(source: str) -> ConversionTable:
    """Read a JSON file of :py:func:`to_json` back into an equal table, with its provenance.

    Args:
        source: The file.

    Returns:
        ConversionTable: The table.

    Raises:
        idtrack.errors.IntegrityError: If a result holds a word outside its vocabulary.
        KeyError: If the document or a result lacks a field.
    """
    with open(source, encoding="utf-8") as handle:
        document = json.load(handle)
    provenance = document.get("provenance")
    return ConversionTable(
        tuple(ConversionResult.from_dict(item) for item in document["results"]),
        None if provenance is None else Provenance.from_dict(provenance),
    )


# --------------------------------------------------------------------------------------------------------------------
# xlsx: the parts of a workbook (Office Open XML, SpreadsheetML), text cells written inline, no dependency

_ESCAPED = re.compile(r"_x[0-9A-Fa-f]{4}_")
_FORBIDDEN = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f]")
_DECLARATION = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_RELATIONS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE = "http://schemas.openxmlformats.org/package/2006/relationships"
_TYPES = "http://schemas.openxmlformats.org/package/2006/content-types"
_OFFICE = "application/vnd.openxmlformats-officedocument.spreadsheetml"


def _escape(text: str) -> str:
    """Return text as XML holds it in an element or an attribute."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _cell_text(value: str) -> str:
    """Return a string as SpreadsheetML holds it: XML-escaped, a character XML forbids as ``_xHHHH_``."""
    value = _ESCAPED.sub(lambda m: "_x005F" + m.group(0), value)
    value = _FORBIDDEN.sub(lambda m: "_x" + format(ord(m.group(0)), "04X") + "_", value)
    return _escape(value)


def _element(name: str, attributes: Mapping[str, Any], content: str | None = None) -> str:
    """Return an XML element, its attributes in the order given."""
    opened = "<" + name + "".join(" " + key + '="' + _escape(str(value)) + '"' for key, value in attributes.items())
    return opened + "/>" if content is None else opened + ">" + content + "</" + name + ">"


def _column(index: int) -> str:
    """Return the letters of a column (0 is ``A``, 26 is ``AA``)."""
    letters = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


def _sheet(table_rows: list[list[Any]]) -> str:
    """Return a worksheet of the rows: integers as numbers, everything else as inline text."""
    rows_xml = []
    for r, values in enumerate(table_rows, start=1):
        cells = []
        for c, value in enumerate(values):
            reference = _column(c) + str(r)
            if isinstance(value, int) and not isinstance(value, bool):
                cells.append(_element("c", {"r": reference}, _element("v", {}, str(value))))
            else:
                text = _element("t", {"xml:space": "preserve"}, _cell_text(str(value)))
                cells.append(_element("c", {"r": reference, "t": "inlineStr"}, _element("is", {}, text)))
        rows_xml.append(_element("row", {"r": r}, "".join(cells)))
    return _DECLARATION + _element("worksheet", {"xmlns": _MAIN}, _element("sheetData", {}, "".join(rows_xml)))


def _provenance_rows(provenance: Provenance | None) -> list[list[Any]]:
    """Return the provenance as rows of a sheet: ``field``, ``value`` (the options as JSON)."""
    listed: list[list[Any]] = [["field", "value"]]
    if provenance is not None:
        for key, value in provenance.to_dict().items():
            if isinstance(value, dict):
                text = json.dumps(value, sort_keys=True)
            else:
                text = "" if value is None else str(value)
            listed.append([key, text])
    return listed


def to_xlsx(
    table: ConversionTable, target: str, symbols: Mapping[str, str] | None = None, strategy: str = "best"
) -> None:
    """Write a table as an xlsx workbook: the sheet ``conversion`` (text cells) and the sheet ``provenance``.

    Args:
        table: The table.
        target: The file (a regular file is written under a temporary name and renamed when complete).
        symbols: See :py:func:`rows`.
        strategy: See :py:func:`row`.

    Raises:
        idtrack.errors.InvalidArgumentError: For a *strategy* other than ``"best"`` or ``"all"``.
    """
    body: list[list[Any]] = [list(COLUMNS)]
    body.extend([values[c] for c in COLUMNS] for values in rows(table, symbols, strategy))
    sheets = {"conversion": _sheet(body), "provenance": _sheet(_provenance_rows(table.provenance))}
    numbers = range(1, len(sheets) + 1)
    types = [
        _element(
            "Default", {"Extension": "rels", "ContentType": "application/vnd.openxmlformats-package.relationships+xml"}
        ),
        _element("Default", {"Extension": "xml", "ContentType": "application/xml"}),
        _element("Override", {"PartName": "/xl/workbook.xml", "ContentType": _OFFICE + ".sheet.main+xml"}),
        _element("Override", {"PartName": "/xl/styles.xml", "ContentType": _OFFICE + ".styles+xml"}),
    ] + [
        _element("Override", {"PartName": f"/xl/worksheets/sheet{i}.xml", "ContentType": _OFFICE + ".worksheet+xml"})
        for i in numbers
    ]
    workbook_relations = [
        _element(
            "Relationship", {"Id": f"rId{i}", "Type": _RELATIONS + "/worksheet", "Target": f"worksheets/sheet{i}.xml"}
        )
        for i in numbers
    ] + [
        _element(
            "Relationship", {"Id": f"rId{len(sheets) + 1}", "Type": _RELATIONS + "/styles", "Target": "styles.xml"}
        )
    ]
    styles = "".join(
        [
            _element("fonts", {"count": 1}, _element("font", {}, _element("sz", {"val": 11}))),
            _element(
                "fills",
                {"count": 2},
                _element("fill", {}, _element("patternFill", {"patternType": "none"}))
                + _element("fill", {}, _element("patternFill", {"patternType": "gray125"})),
            ),
            _element("borders", {"count": 1}, _element("border", {}, "")),
            _element(
                "cellStyleXfs", {"count": 1}, _element("xf", {"numFmtId": 0, "fontId": 0, "fillId": 0, "borderId": 0})
            ),
            _element(
                "cellXfs",
                {"count": 1},
                _element("xf", {"numFmtId": 0, "fontId": 0, "fillId": 0, "borderId": 0, "xfId": 0}),
            ),
            _element("cellStyles", {"count": 1}, _element("cellStyle", {"name": "Normal", "xfId": 0, "builtinId": 0})),
        ]
    )
    parts = {
        "[Content_Types].xml": _DECLARATION + _element("Types", {"xmlns": _TYPES}, "".join(types)),
        "_rels/.rels": _DECLARATION
        + _element(
            "Relationships",
            {"xmlns": _PACKAGE},
            _element(
                "Relationship", {"Id": "rId1", "Type": _RELATIONS + "/officeDocument", "Target": "xl/workbook.xml"}
            ),
        ),
        "xl/workbook.xml": _DECLARATION
        + _element(
            "workbook",
            {"xmlns": _MAIN, "xmlns:r": _RELATIONS},
            _element(
                "sheets",
                {},
                "".join(
                    _element("sheet", {"name": name, "sheetId": i, "r:id": f"rId{i}"})
                    for i, name in zip(numbers, sheets)
                ),
            ),
        ),
        "xl/_rels/workbook.xml.rels": _DECLARATION
        + _element("Relationships", {"xmlns": _PACKAGE}, "".join(workbook_relations)),
        "xl/styles.xml": _DECLARATION + _element("styleSheet", {"xmlns": _MAIN}, styles),
    }
    for i, content in zip(numbers, sheets.values()):
        parts[f"xl/worksheets/sheet{i}.xml"] = content
    buffer = io.BytesIO()  # a zip file is written with seeks; a device or a pipe is then written in one go
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
    with _binary(target) as path, open(path, "wb") as handle:
        handle.write(buffer.getvalue())


__all__ = [
    "COLUMNS",
    "SEPARATOR",
    "authority_symbols",
    "header_lines",
    "read_header",
    "read_json",
    "read_tsv",
    "row",
    "rows",
    "to_frame",
    "to_json",
    "to_tsv",
    "to_xlsx",
]

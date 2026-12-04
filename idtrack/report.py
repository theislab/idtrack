"""The reports of IDTrack: the classes of a join, a crosswalk and a vocabulary map, their tables, the page and the sentence.

A report adds columns and classes to conversions; it never decides a gene. Every row of a join
(:py:mod:`idtrack.join`), a crosswalk (:py:mod:`idtrack.crosswalk`) and a vocabulary map
(:py:mod:`idtrack.vocabulary`) is the answer of :py:meth:`idtrack.API.convert_many`, and each class of
:py:data:`idtrack.results.REPORT_CLASSES` is a function of a result's fields, defined once here:

- :py:func:`join_class`: what became of a feature of one list in a join with another;
- :py:func:`crosswalk_class`: what became of a gene id of one release at another;
- :py:func:`vocabulary_class`: how a feature of a dataset feeds a model's vocabulary.

The tables are written with the provenance of every output of IDTrack (:py:func:`write_table`: TSV, or Parquet where
``pyarrow`` is installed), a join also as one self-contained page (:py:func:`join_html`: no script, no network) with
the sentence a Methods section can print (:py:func:`methods_sentence`).

The two lists of a join and the tokens and features of a vocabulary map are read by the package's default reading of a
list (:py:func:`read_list`).
"""

from __future__ import annotations

import html
import json
from collections.abc import Iterable, Mapping, Sequence
from typing import IO, TYPE_CHECKING, Any

from idtrack import ids, organisms
from idtrack.engine.decide import named
from idtrack.errors import IntegrityError
from idtrack.output import SEPARATOR, header_lines, read_header
from idtrack.results import REPORT_CLASSES, ROUTES, ConversionResult, ConversionTable, Provenance

if TYPE_CHECKING:
    import pandas as pd

    from idtrack.api import API
    from idtrack.releases import ReleaseRange
    from idtrack.results import JoinReport

#: What an exact join does with a feature, per method (the columns ``by_id`` to ``history`` of a join's table): value
#: to meaning. Empty where the method does not apply (a side without gene ids cannot be joined by gene id).
METHOD_OUTCOMES: dict[str, str] = {
    "kept": (
        "The method joins the feature to a feature of the other list, of its gene by IDTrack's reading (or of a gene "
        "that reading cannot give: one side has no answer)."
    ),
    "lost": "The method joins the feature to no feature of the other list.",
    "another_gene": (
        "The method joins the feature only to features of the other list that IDTrack's reading puts on other genes: "
        "joined to another gene."
    ),
}

#: The statuses that are a class of their own in every report, before any other rule: status to class.
STATUS_CLASSES: dict[str, str] = {
    "not_found": "not_found",
    "unknown_version": "not_found",
    "unresolved": "unresolved",
    "tie": "tie",
    "error": "error",
}

#: The words of a route in a sentence (:py:func:`methods_sentence`): route to words.
ROUTE_WORDS: dict[str, str] = {
    "same_id": "the identifier itself",
    "gene_record": "Ensembl's gene id history",
    "transcript_record": "Ensembl's record of the gene's transcripts",
    "inferred": "IDTrack's inference (the identical place, or an identifier two genes carried)",
}

#: The pip extra that writes Parquet tables.
PARQUET_EXTRA = "parquet"

#: The key of a Parquet file's metadata that holds its provenance (JSON).
PARQUET_PROVENANCE_KEY = b"idtrack_provenance"


# ----------------------------------------------------------------------------------------------------------------------
# Reading a list


def read_list(
    api: API,
    identifiers: Sequence[str],
    from_release: int | ReleaseRange | str | None,
    to_release: int | None,
    to_database: str | None,
) -> ConversionTable:
    """Read a list as the package reads a list by default: one call, the same for a join, a vocabulary and a dataset.

    The list is dated from its own identifiers and each identifier is read at that range (``"infer"``), unless the
    caller gave a release, a range or ``None`` (:py:meth:`idtrack.API.convert_many`).

    Args:
        api: The API.
        identifiers: The list's identifiers, in order.
        from_release: Where the list is read: ``"infer"``, a release, a range or ``None``.
        to_release: The target release (``None``: the graph's snapshot).
        to_database: The database of the targets (``None``: Ensembl gene ids).

    Returns:
        ConversionTable: One result per identifier, in order, with its provenance.

    Raises:
        idtrack.errors.InputError: For a release, a range or a database :py:meth:`idtrack.API.convert_many` refuses.
    """
    return api.convert_many(list(identifiers), from_release, to_release, to_database)


# ----------------------------------------------------------------------------------------------------------------------
# The classes


def answered(result: ConversionResult) -> bool:
    """Return ``True`` for a result with an answer that one or more genes give and no error (a join's partner).

    Args:
        result: The result.

    Returns:
        bool: The result's status is ``converted``, ``tie`` or ``no_target`` and it names one or more genes.
    """
    return result.status in ("converted", "tie", "no_target") and bool(result.genes)


def method_outcome(genes: frozenset[str], partners: Iterable[frozenset[str]]) -> str:
    """Return what an exact join does with a feature (a key of :py:data:`METHOD_OUTCOMES`).

    Args:
        genes: The feature's genes by IDTrack's reading (empty without an answer).
        partners: The genes of each feature of the other list that the method joins it to (empty sets for features
            without an answer).

    Returns:
        str: ``lost`` without a partner; ``another_gene`` where the feature has genes, a partner has genes, and no
        partner shares one; else ``kept``.
    """
    partners = list(partners)
    if not partners:
        return "lost"
    if genes and any(partners) and all(not (genes & other) for other in partners):
        return "another_gene"
    return "kept"


def join_class(result: ConversionResult, merged: bool, history: str, exact: str, by_id: bool) -> str:
    """Return the class of a feature in a join (a key of ``REPORT_CLASSES["join"]``), from its result and the outcomes.

    In this order: a status of its own (``not_found`` also for a version the graph does not hold, ``unresolved``,
    ``tie``, ``error``); ``merged_in_list`` where another feature of the same list reaches one of its genes; then by what the
    join through identifier history (*history*) and exact matching (*exact*: by gene id, then by symbol) do with it:
    both join it to its gene, ``kept``; exact matching joins it only to another gene, ``another_gene_by_symbol``;
    history joins it and exact matching does not, ``restored``; neither, ``lost_by_id`` where both lists hold gene ids
    and else ``lost_by_symbol``.

    Args:
        result: The feature's conversion.
        merged: Another feature of its list, with one gene, reaches one of its genes.
        history: The outcome of the join through identifier history, ``kept`` or ``lost``.
        exact: The outcome of exact matching by gene id, then by symbol (:py:data:`METHOD_OUTCOMES`; empty where
            neither applies).
        by_id: Both lists hold gene ids (exact matching by gene id applies).

    Returns:
        str: The class.
    """
    if result.status in STATUS_CLASSES:
        return STATUS_CLASSES[result.status]
    if merged:
        return "merged_in_list"
    if exact == "another_gene":
        return "another_gene_by_symbol"
    if history == "kept":
        return "kept" if exact == "kept" else "restored"
    return "lost_by_id" if by_id else "lost_by_symbol"


def first_statement(result: ConversionResult) -> tuple[str | None, tuple[str, ...]]:
    """Return the kind of statement that spoke first for a result, and the genes it names, from its rows of evidence.

    The rows are read by :py:func:`idtrack.engine.decide.named`, the one reading of the rows the engine's decision
    makes: the first kind of statement in the order record, content, place that names a gene.

    Args:
        result: The result.

    Returns:
        tuple[str | None, tuple[str, ...]]: The kind (``None`` where no kind names a gene) and its genes.
    """
    said = named(result.evidence, result.assembly_relation)
    for statement in ("record", "content", "place"):
        if said.get(statement):
            return statement, said[statement]
    return None, ()


def crosswalk_class(result: ConversionResult, old_id: str, active_at_old: Mapping[str, bool]) -> str:
    """Return the class of a gene id of one release at another (a key of ``REPORT_CLASSES["crosswalk"]``).

    A function of the result's fields, in this order: no gene at the later release (the status ``unresolved``, or
    ``not_found`` or ``unknown_version``), ``retired``; a conversion that raised, ``error``; a tie where Ensembl's
    record spoke first and names several genes, ``split``; any other tie, ``tie``; one gene the content decided (the
    gene that holds the transcripts), ``restored_by_transcript``; one the identical place or a shared identifier
    decided, ``inferred``; else, of the record's one gene: the id itself, ``same``; a gene whose id was already active
    at the earlier release, ``merged_into_present``; any other, ``replaced``.

    Args:
        result: The conversion of the gene id from the earlier release to the later.
        old_id: The gene id, without version.
        active_at_old: For each gene of the answer (with version), whether its stable id was active at the earlier
            release.

    Returns:
        str: The class.
    """
    if result.status in ("not_found", "unknown_version", "unresolved"):
        return "retired"
    if result.status == "error":
        return "error"
    if result.status == "tie":
        statement, genes = first_statement(result)
        return "split" if statement == "record" and len(genes) > 1 else "tie"
    if result.decided_by == "content":
        return "restored_by_transcript"
    if result.decided_by in ("place", "shared_identifier"):
        return "inferred"
    (gene,) = result.genes[:1] or ("",)
    if ids.split(gene)[0] == old_id:
        return "same"
    return "merged_into_present" if active_at_old.get(gene, False) else "replaced"


def vocabulary_class(tokens: Sequence[int], exact: Sequence[int], exact_elsewhere: bool, status: str) -> str:
    """Return how a feature feeds a vocabulary (a key of ``REPORT_CLASSES["vocab"]``).

    Args:
        tokens: The tokens the feature's genes reach by IDTrack's reading (positions in the vocabulary).
        exact: The tokens exact matching feeds it to (the same string, or the same gene id without version).
        exact_elsewhere: Exact matching fills the one token of *tokens* from another feature.
        status: The feature's status.

    Returns:
        str: ``error`` for a conversion that raised; several tokens, ``tie``; none, ``dropped``; its one token is one
        exact matching gives it, ``fed``; exact matching gives it other tokens, ``another_token``; exact matching gives
        it none: ``fed_after_history`` where another feature fills that token by exact matching, ``zero_filled`` where
        exact matching leaves the token with zeros.
    """
    if status == "error":
        return "error"
    if len(tokens) > 1:
        return "tie"
    if not tokens:
        return "dropped"
    if tokens[0] in exact:
        return "fed"
    if exact:
        return "another_token"
    return "fed_after_history" if exact_elsewhere else "zero_filled"


def check_classes(report: str, classes: Iterable[str]) -> None:
    """Check that every class is one of the report's vocabulary (``REPORT_CLASSES[report]``).

    Args:
        report: The report: ``join``, ``crosswalk`` or ``vocab``.
        classes: The classes of its rows.

    Raises:
        idtrack.errors.IntegrityError: For a class outside it (a fault of the package, never of the caller).
    """
    known = set(REPORT_CLASSES[report])
    unknown = sorted(set(classes) - known)
    if unknown:
        raise IntegrityError(f"A {report} report holds classes outside its vocabulary: {unknown}.")


# ----------------------------------------------------------------------------------------------------------------------
# What a row says in one line


def authority_symbol(api: API, gene: str, release: int) -> str:
    """Return the organism's name authority's symbol of a gene at a release (empty where none).

    The rule of the standard column ``symbol`` (:py:func:`idtrack.output.authority_symbols`): the gene's name in the
    first of the organism's symbol databases (:py:data:`idtrack.organisms.SYMBOL_DATABASES`) that gives it one at the
    release, not a synonym; several, joined by ``,``.

    Args:
        api: The API.
        gene: An Ensembl gene id with version.
        release: The release.

    Returns:
        str: The symbol.
    """
    databases = organisms.SYMBOL_DATABASES.get(api.graph.organism or "", ())
    found: dict[str, set[str]] = {}
    for name in api.graph.names_of(gene, release):
        if not name.synonym and name.database in databases:
            found.setdefault(name.database, set()).add(name.name)
    for database in databases:
        if found.get(database):
            return ",".join(sorted(found[database]))
    return ""


def _score(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


def path_line(result: ConversionResult) -> str:
    """Return what an answer rests on in one line, from its rows of evidence (no explained path is needed).

    Per gene of the answer, its first row that counts: the events of Ensembl's history that carried it, each as
    ``earlier → later (old→new release, score)``; the transcripts that the gene holds; the identical place; or the
    identifiers a shared identifier went through. The genes of a tie are joined by a vertical bar.

    Args:
        result: The result.

    Returns:
        str: The line; the first note's text where the result has no answer.
    """
    parts = []
    for gene in result.genes:
        rows = [row for row in result.evidence_of(gene) if row.votes] or list(result.evidence_of(gene))
        if not rows:
            parts.append(gene)
            continue
        row = rows[0]
        start = f"{row.entry_gene} ({row.read_release})" if row.entry_gene else ""
        if row.events:
            steps = ", ".join(f"{e[0]} → {e[1]} ({e[2]}→{e[3]}, {_score(e[4])})" for e in row.events)
            parts.append(f"{start}: {steps}" if start else steps)
        elif row.kind == "same_id":
            parts.append(f"{gene} listed at {row.held_release}")
        else:
            objects = ", ".join(row.objects[:3]) + (" …" if len(row.objects) > 3 else "")
            what = {
                "kept_transcript": "holds its transcripts",
                "transcript_history": "holds its transcripts' successors",
                "kept_translation": "holds its translations",
                "translation_history": "holds its translations' successors",
                "same_coordinates": "lies at its identical place",
                "shared_identifier": "carried the same identifier",
            }.get(row.kind, row.kind)
            parts.append(f"{start} → {gene} ({row.held_release}) {what}" + (f": {objects}" if objects else ""))
    if parts:
        return " | ".join(parts)
    return result.notes[0].text if result.notes else ""


# ----------------------------------------------------------------------------------------------------------------------
# Tables


def write_table(frame: pd.DataFrame, provenance: Provenance | None, target: str | IO[str]) -> None:
    """Write a report's table with its provenance: TSV (comment lines, a header, one line per row), or Parquet.

    A path ending in ``.parquet`` is written as Parquet (the extra ``parquet``: ``pip install "idtrack[parquet]"``),
    the provenance as JSON in the file's metadata under :py:data:`PARQUET_PROVENANCE_KEY`; anything else as TSV, the
    provenance first as the comment lines of every table of IDTrack (:py:func:`idtrack.output.header_lines`).

    Args:
        frame: The table.
        provenance: Its provenance.
        target: A path, or an open text handle (TSV).

    Raises:
        ImportError: For Parquet without ``pyarrow``.
    """
    from idtrack.output import _binary, _text

    if isinstance(target, str) and target.endswith(".parquet"):
        pa, pq = _pyarrow()
        table = pa.Table.from_pandas(frame, preserve_index=False)
        metadata = dict(table.schema.metadata or {})
        if provenance is not None:
            metadata[PARQUET_PROVENANCE_KEY] = json.dumps(provenance.to_dict(), sort_keys=True).encode("utf-8")
        with _binary(target) as path:
            pq.write_table(table.replace_schema_metadata(metadata), path)
        return
    with _text(target) as handle:
        for line in header_lines(provenance):
            handle.write(line + "\n")
        frame.to_csv(handle, sep="\t", index=False, lineterminator="\n")


def read_table(source: str) -> tuple[pd.DataFrame, Provenance | None]:
    """Read a report's table back (:py:func:`write_table`): its rows (from TSV every column as text) and its provenance.

    Args:
        source: A TSV or a Parquet file.

    Returns:
        tuple[pandas.DataFrame, Provenance | None]: The rows and the provenance (``None`` where the file holds none).

    Raises:
        ImportError: For Parquet without ``pyarrow``.
    """
    import pandas as pd

    if source.endswith(".parquet"):
        _, pq = _pyarrow()
        table = pq.read_table(source)
        metadata = table.schema.metadata or {}
        provenance = None
        if PARQUET_PROVENANCE_KEY in metadata:
            provenance = Provenance.from_dict(json.loads(metadata[PARQUET_PROVENANCE_KEY]))
        return table.to_pandas(), provenance
    with open(source, encoding="utf-8", newline="") as handle:
        lines = handle.read().split("\n")
    comments = []
    while lines and lines[0].startswith("# "):
        comments.append(lines.pop(0))
    import io

    frame = pd.read_csv(io.StringIO("\n".join(lines)), sep="\t", dtype=str, keep_default_na=False)
    return frame, read_header(comments)


def _pyarrow() -> tuple[Any, Any]:
    """Import pyarrow, or say which extra installs it."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ImportError(
            f'Writing or reading Parquet needs pyarrow: pip install "idtrack[{PARQUET_EXTRA}]" (or use .tsv).'
        ) from error
    return pa, pq


def counted(frame: pd.DataFrame, column: str, vocabulary: Iterable[str], counts: str | None) -> dict[str, Any]:
    """Count the rows of a table per value of a column, in a vocabulary's order.

    Args:
        frame: The table.
        column: The column.
        vocabulary: The values, in order (each counted, ``0`` where none).
        counts: The column of counts to sum per value, or ``None``.

    Returns:
        dict[str, Any]: Value to ``{"features": n}``, with ``"counts"`` (a sum, a float) where *counts* is given.
    """
    keys = list(vocabulary)
    found: dict[str, Any] = {}
    for key in keys:
        rows = frame[frame[column] == key]
        entry: dict[str, Any] = {"features": len(rows)}
        if counts is not None:
            entry["counts"] = float(rows[counts].sum())
        found[key] = entry
    return found


# ----------------------------------------------------------------------------------------------------------------------
# A join's page and sentence


def _range_words(read_at: str | None) -> str:
    if not read_at:
        return "where the graph holds each identifier"
    first, _, last = read_at.partition("-")
    return f"Ensembl {first}" if not last else f"Ensembl {first} to {last}"


def methods_sentence(report: JoinReport) -> str:
    """Return the sentence a Methods section prints for a join, filled with the call's version, graph and counts.

    Args:
        report: The join's report.

    Returns:
        str: The sentence.
    """
    provenance = report.provenance
    summary = report.summary
    sides = summary["sides"]
    digest = provenance.graph_digest or "none (a graph made in memory)"
    graph = (
        f"graph {provenance.organism} {provenance.first_release}-{provenance.snapshot_release}, content digest {digest}"
    )
    a, b = sides["a"], sides["b"]
    dated = [info["from_release"] == "infer" for info in (a, b)]
    read = (
        f"the first list ({a['features']} features) was read at {_range_words(a['read_at'])} and the second "
        f"({b['features']} features) at {_range_words(b['read_at'])}"
    )
    if all(dated):
        read += ", as their identifiers date them"
    elif any(dated):
        read += f" (the {'first' if dated[0] else 'second'} as its identifiers date it)"
    target = summary["to_release"]
    routes = {route: 0 for route in ROUTES}
    for side in ("a", "b"):
        for route, entry in summary["routes"][side].items():
            if route in routes:
                routes[route] += entry["features"]
    recorded = routes["same_id"] + routes["gene_record"]
    parts = [f"{recorded} on the identifier itself or Ensembl's gene id history"]
    if routes["transcript_record"]:
        parts.append(f"{routes['transcript_record']} on {ROUTE_WORDS['transcript_record']}")
    parts.append(f"{routes['inferred']} on {ROUTE_WORDS['inferred']}")
    classes = {key: 0 for key in summary["classes"]["a"]}
    for side in ("a", "b"):
        for key, entry in summary["classes"][side].items():
            classes[key] = classes.get(key, 0) + entry["features"]
    without = classes.get("unresolved", 0) + classes.get("not_found", 0)
    ties, restored = classes.get("tie", 0), classes.get("restored", 0)
    return (
        f"Gene lists were joined with IDTrack {provenance.package_version} ({graph}): {read}, and each feature was "
        f"carried to Ensembl {target} through the identifier history; of the features with one gene, "
        f"{', '.join(parts[:-1])} and {parts[-1]}; {_features(ties)} {'was a tie' if ties == 1 else 'were ties'} of "
        f"several genes, {without} had no gene at Ensembl {target}, and {_features(restored)} that exact matching "
        f"lost {'was' if restored == 1 else 'were'} joined through identifier history."
    )


def _features(n: int) -> str:
    return f"{n} feature" if n == 1 else f"{n} features"


_STYLE = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:2rem auto;max-width:72rem;padding:0 1rem;
color:#1d2330;background:#fff;line-height:1.45}
h1{font-size:1.5rem;margin-bottom:.2rem}h2{font-size:1.15rem;margin-top:2rem;border-bottom:1px solid #d6dbe4}
table{border-collapse:collapse;margin:.6rem 0;font-size:.9rem}
th,td{border:1px solid #d6dbe4;padding:.25rem .55rem;text-align:left;vertical-align:top}
th{background:#f1f4f8}td.n{text-align:right;font-variant-numeric:tabular-nums}
p.lede{color:#4a5468}code{font-size:.85rem}.methods{background:#f7f8fb;border-left:3px solid #6b7ea8;padding:.6rem 1rem}
"""


def _cell(value: Any, number: bool = False) -> str:
    text = html.escape("" if value is None else str(value))
    return f'<td class="n">{text}</td>' if number else f"<td>{text}</td>"


def number_text(value: float) -> str:
    """Return a count as a report prints it: a whole number with thousands separators, else one decimal.

    Args:
        value: The count.

    Returns:
        str: ``6,280,125`` for a whole number, ``12.5`` otherwise.
    """
    return f"{int(value):,}" if float(value).is_integer() else f"{value:,.1f}"


def _class_table(summary: dict[str, Any], key: str, meanings: Mapping[str, str], with_counts: bool) -> list[str]:
    head = "<tr><th>class</th><th>meaning</th><th>first list</th><th>second list</th>"
    if with_counts:
        head += "<th>counts, first</th><th>counts, second</th>"
    lines = ["<table>", head + "</tr>"]
    for name in summary[key]["a"]:
        a, b = summary[key]["a"][name], summary[key]["b"][name]
        cells = [_cell(name), _cell(meanings.get(name, "")), _cell(number_text(a["features"]), True)]
        cells.append(_cell(number_text(b["features"]), True))
        if with_counts:
            cells.append(_cell(number_text(a["counts"]) if "counts" in a else "", True))
            cells.append(_cell(number_text(b["counts"]) if "counts" in b else "", True))
        lines.append("<tr>" + "".join(cells) + "</tr>")
    lines.append("</table>")
    return lines


def join_html(report: JoinReport) -> str:
    """Return a join's report as one self-contained HTML page: no script, no network, the style inline.

    The page holds the two lists and how each was read, the features per class (and their counts where given), what
    every method of joining does with them, the most counted features of each class with what their answer rests on,
    the Methods sentence and the provenance.

    Args:
        report: The join's report.

    Returns:
        str: The page.
    """
    from idtrack.results import JOIN_METHODS

    summary = report.summary
    provenance = report.provenance
    with_counts = bool(summary["with_counts"])
    out = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8"/>',
        "<title>IDTrack join report</title>",
        f"<style>{_STYLE}</style>",
        "</head>",
        "<body>",
        "<h1>Two gene lists joined</h1>",
        f'<p class="lede">IDTrack {html.escape(provenance.package_version)}, graph '
        f"{html.escape(provenance.organism)} {provenance.first_release}-{provenance.snapshot_release}; every feature "
        f"carried to Ensembl {summary['to_release']}. Each class is a function of the feature's conversion; where a "
        "class says that a feature is joined to another gene, the gene is the one of IDTrack's reading.</p>",
        "<h2>The lists</h2>",
        "<table><tr><th>list</th><th>what was read</th><th>features</th><th>read at</th><th>dating</th></tr>",
    ]
    for side, label in (("a", "first"), ("b", "second")):
        info = summary["sides"][side]
        out.append(
            "<tr>"
            + _cell(label)
            + _cell(info["source"])
            + _cell(number_text(info["features"]), True)
            + _cell(info["read_at"] or "")
            + _cell(info["dating"] or "")
            + "</tr>"
        )
    out.append("</table>")
    out.append("<h2>What became of each feature</h2>")
    out.extend(_class_table(summary, "classes", REPORT_CLASSES["join"], with_counts))
    out.append("<h2>Each method of joining</h2>")
    out.append(
        "<table><tr><th>method</th><th>meaning</th><th>list</th><th>kept</th><th>lost</th>"
        "<th>joined to another gene</th></tr>"
    )
    for method, meaning in JOIN_METHODS.items():
        for side, label in (("a", "first"), ("b", "second")):
            entry = summary["methods"][method][side]
            if entry is None:
                continue
            out.append(
                "<tr>"
                + _cell(method)
                + _cell(meaning)
                + _cell(label)
                + "".join(_cell(number_text(entry[k]["features"]), True) for k in ("kept", "lost", "another_gene"))
                + "</tr>"
            )
    out.append("</table>")
    out.append("<h2>What the answers rest on</h2>")
    out.extend(_class_table(summary, "routes", ROUTES, with_counts))
    out.append("<h2>The most counted features of each class</h2>" if with_counts else "<h2>Features of each class</h2>")
    for name, frame in report.top.items():
        if frame.empty:
            continue
        out.append(f"<h3>{html.escape(name)}</h3>")
        out.append("<table><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in frame.columns) + "</tr>")
        for row in frame.itertuples(index=False):
            out.append("<tr>" + "".join(_cell(v) for v in row) + "</tr>")
        out.append("</table>")
    out.append("<h2>Methods</h2>")
    out.append(f'<p class="methods">{html.escape(methods_sentence(report))}</p>')
    out.append("<h2>Provenance</h2>")
    out.append("<pre>" + html.escape("\n".join(header_lines(provenance))) + "</pre>")
    out.extend(["</body>", "</html>", ""])
    return "\n".join(out)


def write_join_html(report: JoinReport, target: str) -> None:
    """Write a join's page (:py:func:`join_html`) to a file.

    Args:
        report: The join's report.
        target: The file.
    """
    from idtrack.output import _text

    with _text(target) as handle:
        handle.write(join_html(report))


def join_text(report: JoinReport) -> str:
    """Return a join's summary as lines of text: the lists, the classes, the methods, the sentence.

    Args:
        report: The join's report.

    Returns:
        str: The text (lines joined by newlines, without a final one).
    """
    from idtrack.results import JOIN_METHODS

    summary = report.summary
    with_counts = bool(summary["with_counts"])
    lines = []
    for side, label in (("a", "A"), ("b", "B")):
        info = summary["sides"][side]
        lines.append(f"{label}: {info['source']}: {info['features']} features, read at {info['read_at'] or '-'}")
    lines.append(f"to: Ensembl {summary['to_release']}")
    lines.append("class\tA\tB" + ("\tcounts A\tcounts B" if with_counts else ""))
    for name in summary["classes"]["a"]:
        a, b = summary["classes"]["a"][name], summary["classes"]["b"][name]
        line = f"{name}\t{a['features']}\t{b['features']}"
        if with_counts:
            line += "\t" + "\t".join(number_text(e["counts"]) if "counts" in e else "" for e in (a, b))
        lines.append(line)
    lines.append("method\tlist\tkept\tlost\tanother_gene")
    for method in JOIN_METHODS:
        for side, label in (("a", "A"), ("b", "B")):
            entry = summary["methods"][method][side]
            if entry is not None:
                values = "\t".join(str(entry[k]["features"]) for k in ("kept", "lost", "another_gene"))
                lines.append(f"{method}\t{label}\t{values}")
    lines.append(f"Methods: {methods_sentence(report)}")
    return "\n".join(lines)


def symbols_of(api: API, genes: Iterable[str], release: int) -> dict[str, str]:
    """Return the name authority's symbol of each gene at a release (:py:func:`authority_symbol`), where it has one.

    Args:
        api: The API.
        genes: Ensembl gene ids with version.
        release: The release.

    Returns:
        dict[str, str]: Gene to symbol.
    """
    found = {}
    for gene in dict.fromkeys(genes):
        symbol = authority_symbol(api, gene, release)
        if symbol:
            found[gene] = symbol
    return found


def joined(values: Iterable[str]) -> str:
    """Join values of one cell with the separator of every table (``;``).

    Args:
        values: The values, in order.

    Returns:
        str: The cell.
    """
    return SEPARATOR.join(values)


__all__ = [
    "METHOD_OUTCOMES",
    "PARQUET_EXTRA",
    "PARQUET_PROVENANCE_KEY",
    "ROUTE_WORDS",
    "STATUS_CLASSES",
    "answered",
    "authority_symbol",
    "check_classes",
    "counted",
    "crosswalk_class",
    "first_statement",
    "join_class",
    "join_html",
    "join_text",
    "joined",
    "method_outcome",
    "methods_sentence",
    "number_text",
    "path_line",
    "read_list",
    "read_table",
    "symbols_of",
    "vocabulary_class",
    "write_join_html",
    "write_table",
]

"""Two gene lists joined: per feature, what an exact join does and what reading through identifier history does.

:py:func:`join` reads each list by the package's default reading (:py:func:`idtrack.report.read_list`: dated from its
own identifiers, each read at that range) and carries every feature to one target release. Two features are joined
**through identifier history** when IDTrack's answers of the two share a gene at the target. Beside that join, the
report computes the exact joins a reader would otherwise make, by stated rules, so that the comparison can be made
again from the table alone:

- **by gene id**: equal gene ids without their version (``ENSG00000141510.11`` and ``ENSG00000141510``), where both
  lists hold a column of gene ids;
- **by symbol**: equal symbols, where both lists hold names; a symbol written as another symbol of its list followed
  by ``-``, ``.`` or ``_`` and digits, that the graph holds as no name at any release, is read without that suffix
  (a single-cell tool's suffix for repeated names: ``TBCE-1`` is ``TBCE``; ``IGHV3-30-2``, a name of its own, stays);
- **by gene id, then by symbol**: by gene id; a feature that this joins to nothing, by its symbol among the features
  of the other list whose gene ids are not in its own list;
- **the release-aware baseline**: each list read with its own release's table and Ensembl's gene record walked to the
  target (the genes of :py:attr:`idtrack.results.ConversionResult.record_answer`), joined where they share a gene.

What each method does with a feature is one of :py:data:`idtrack.report.METHOD_OUTCOMES`, judged by IDTrack's
reading: ``another_gene`` where the method joins the feature only to features whose answers name other genes. The
feature's class (``REPORT_CLASSES["join"]``) is :py:func:`idtrack.report.join_class` of its result and outcomes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from idtrack import ids, report
from idtrack.errors import ArgumentTypeError, InvalidArgumentError
from idtrack.lists import read_gene_list
from idtrack.output import authority_symbols, row
from idtrack.results import (
    JOIN_METHODS,
    REPORT_CLASSES,
    ROUTES,
    STANDARD_COLUMNS,
    ConversionResult,
    GeneList,
    JoinReport,
)

if TYPE_CHECKING:
    import pandas as pd

    from idtrack.api import API
    from idtrack.releases import ReleaseRange
    from idtrack.results import ConversionTable

#: The columns of a join's table after the standard columns, in order: column to content.
JOIN_COLUMNS: dict[str, str] = {
    "exact_id": "The feature's gene id without version, as exact matching by gene id compares it (empty without one).",
    "exact_symbol": (
        "The feature's symbol as exact matching by symbol compares it: without a single-cell tool's suffix for a "
        "repeated name (empty without one)."
    ),
    "partner": "The features of the other list whose answers share a gene with this one's, joined by ``;``.",
    "counts": "The feature's counts, summed over cells, where the list gives them (empty otherwise).",
    "by_id": "What exact matching by gene id does with the feature (:py:data:`idtrack.report.METHOD_OUTCOMES`).",
    "by_symbol": "What exact matching by symbol does with it.",
    "by_id_then_symbol": "What exact matching by gene id, then by symbol, does with it.",
    "release_aware": "What the release-aware baseline does with it (Ensembl's gene record walked from each list's release).",
    "history": "What the join through identifier history does with it: ``kept`` or ``lost``.",
    "report_class": "The feature's class, a key of ``REPORT_CLASSES['join']`` (:py:func:`idtrack.report.join_class`).",
    "rests_on": "What the answer rests on, in one line (:py:func:`idtrack.report.path_line`).",
}

#: The columns of a join's table, in order: the feature's side and position, the symbol the list wrote, the
#: :py:data:`idtrack.results.STANDARD_COLUMNS`, then :py:data:`JOIN_COLUMNS`.
TABLE_COLUMNS: tuple[str, ...] = ("side", "position", "written_symbol", *STANDARD_COLUMNS, *JOIN_COLUMNS)

#: The columns of each frame of a join's ``top``, in order.
TOP_COLUMNS: tuple[str, ...] = ("side", "query", "counts", "gene", "symbol", "route", "rests_on")

#: The columns of a join's table and ``top`` that hold numbers, with their dtype; every other column holds text. A
#: feature of a list without counts has none (``NaN``; ``null`` in JSON).
NUMBER_COLUMNS: dict[str, str] = {"position": "int64", "candidates": "int64", "counts": "float64"}

#: How many features of each class the report's ``top`` lists.
TOP = 5

_SIDES = ("a", "b")


def _gene_list(value: Any, name: str) -> GeneList:
    """Return a side as a gene list: a :py:class:`GeneList` as it is, anything else read by the rules of the lists."""
    if isinstance(value, GeneList):
        return value
    if isinstance(value, str) and not value:
        raise InvalidArgumentError(f"`{name}` is an empty string, not a list or a path.", argument=name)
    return read_gene_list(value)


def _counts(given: Any, listed: GeneList, name: str) -> tuple[float, ...] | None:
    """Return a side's counts per feature: those given, else those its list was read with, else ``None``."""
    if given is None:
        return listed.counts
    if isinstance(given, (str, bytes)) or not isinstance(given, Iterable):
        raise ArgumentTypeError(f"`{name}` must be a sequence of numbers, one per feature.", argument=name)
    values = list(given)
    if len(values) != len(listed):
        raise InvalidArgumentError(
            f"`{name}` holds {len(values)} counts for {len(listed)} features.", argument=name, value=str(len(values))
        )
    try:
        return tuple(float(v) for v in values)
    except (TypeError, ValueError) as error:
        raise ArgumentTypeError(f"`{name}` holds a value that is not a number: {error}.", argument=name) from error


def _exact_ids(listed: GeneList) -> list[str] | None:
    """Return each feature's gene id without version, where the list holds a column of gene ids."""
    if listed.ids is None:
        return None
    return [ids.stable_id_of(value.strip()) for value in listed.ids]


def _exact_symbols(api: API, listed: GeneList) -> list[str] | None:
    """Return each feature's symbol as exact matching by symbol compares it, where the list holds names."""
    if listed.symbols is not None:
        written = list(listed.symbols)
    elif listed.ids is None:
        written = list(listed.identifiers)
    else:
        return None
    present = set(written)
    known: dict[str, bool] = {}
    symbols = []
    for value in written:
        suffix = ids.NUMBERED_SUFFIX.match(value)
        if suffix is not None and suffix.group(1) in present:
            if value not in known:
                known[value] = bool(api.graph.genes_named(value)) if not value.startswith(ids.SYNONYM_PREFIX) else True
            if not known[value]:
                value = suffix.group(1)
        symbols.append(value)
    return symbols


class _Side:
    """One list of a join: its features' conversions, genes and exact keys."""

    def __init__(self, api: API, listed: GeneList, counts: tuple[float, ...] | None, table: ConversionTable) -> None:
        self.listed = listed
        self.counts = counts
        self.table = table
        self.results: list[ConversionResult] = list(table)
        self.genes = [frozenset(r.genes) if report.answered(r) else frozenset() for r in self.results]
        self.record = [frozenset(r.record_answer or ()) for r in self.results]
        self.ids = _exact_ids(listed)
        self.symbols = _exact_symbols(api, listed)
        self.by_gene = _index((g for g in genes) for genes in self.genes)
        self.by_record = _index((g for g in genes) for genes in self.record)
        self.by_id = _index(([] if not v else [v]) for v in (self.ids or ()))
        self.by_symbol = _index(([] if not v else [v]) for v in (self.symbols or ()))
        # the genes several features of this list reach, each with one gene
        single: dict[str, int] = {}
        for result, genes in zip(self.results, self.genes):
            if result.status in ("converted", "no_target"):
                for gene in genes:
                    single[gene] = single.get(gene, 0) + 1
        self.shared = {gene for gene, n in single.items() if n > 1}


def _index(keys_per_feature: Iterable[Iterable[str]]) -> dict[str, list[int]]:
    found: dict[str, list[int]] = {}
    for position, keys in enumerate(keys_per_feature):
        for key in keys:
            found.setdefault(key, []).append(position)
    return found


def _partners(keys: Iterable[str], index: Mapping[str, list[int]]) -> list[int]:
    return sorted({position for key in keys for position in index.get(key, ())})


def _outcome(side: _Side, other: _Side, position: int, partners: list[int]) -> str:
    return report.method_outcome(side.genes[position], (other.genes[p] for p in partners))


def _table(api: API, side: _Side, other: _Side, name: str, symbols: Mapping[str, str]) -> pd.DataFrame:
    """Return one side's rows of the join's table."""
    import pandas as pd

    by_id = side.ids is not None and other.ids is not None
    by_symbol = side.symbols is not None and other.symbols is not None
    own_ids = set(side.ids or ())
    rows = []
    for position, result in enumerate(side.results):
        genes = side.genes[position]
        outcomes: dict[str, str] = {}
        history = _partners(genes, other.by_gene)
        outcomes["history"] = "kept" if history else "lost"
        id_partners: list[int] = []
        if by_id and side.ids is not None:
            id_partners = _partners([side.ids[position]] if side.ids[position] else [], other.by_id)
            outcomes["by_id"] = _outcome(side, other, position, id_partners)
        symbol_partners: list[int] = []
        if by_symbol and side.symbols is not None:
            key = side.symbols[position]
            symbol_partners = _partners([key] if key else [], other.by_symbol)
            outcomes["by_symbol"] = _outcome(side, other, position, symbol_partners)
        if by_id or by_symbol:
            if id_partners:
                then = id_partners
            elif by_id:
                then = [p for p in symbol_partners if (other.ids or [""])[p] not in own_ids]
            else:
                then = symbol_partners
            outcomes["by_id_then_symbol"] = _outcome(side, other, position, then)
        record = _partners(side.record[position], other.by_record)
        outcomes["release_aware"] = _outcome(side, other, position, record)
        merged = result.status in ("converted", "no_target") and bool(genes & side.shared)
        exact = outcomes.get("by_id_then_symbol", "")
        line = {
            "side": name,
            "position": position,
            "written_symbol": "" if side.listed.symbols is None else side.listed.symbols[position],
            **row(result, symbols),
            "exact_id": "" if side.ids is None else side.ids[position],
            "exact_symbol": "" if side.symbols is None else side.symbols[position],
            "partner": report.joined(dict.fromkeys(other.results[p].query_id for p in history)),
            "counts": None if side.counts is None else side.counts[position],
            **{method: outcomes.get(method, "") for method in JOIN_METHODS},
            "report_class": report.join_class(result, merged, outcomes["history"], exact, by_id),
            "rests_on": report.path_line(result),
        }
        rows.append(line)
    frame = pd.DataFrame(rows, columns=list(TABLE_COLUMNS))
    frame["counts"] = pd.to_numeric(frame["counts"], errors="coerce")
    return frame


def _side_summary(side: _Side, table: ConversionTable, given: Any) -> dict[str, Any]:
    options = table.provenance.options if table.provenance is not None else {}
    read_at = options.get("read_at", options.get("from_release"))
    return {
        "source": side.listed.source,
        "kind": side.listed.kind,
        "features": len(side.listed),
        "distinct": len(set(side.listed.identifiers)),
        "from_release": given if given is None or isinstance(given, (int, str)) else str(given),
        "read_at": None if read_at in (None, "infer") else str(read_at),
        "dating": options.get("dating"),
        "counts": side.counts is not None,
    }


def _methods(frames: Mapping[str, pd.DataFrame], with_counts: Mapping[str, bool]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for method in JOIN_METHODS:
        found[method] = {}
        for name, frame in frames.items():
            applies = frame[method] != ""
            if not applies.any():
                found[method][name] = None
                continue
            found[method][name] = report.counted(
                frame[applies], method, report.METHOD_OUTCOMES, "counts" if with_counts[name] else None
            )
    return found


def _top(frame: pd.DataFrame, with_counts: bool) -> dict[str, pd.DataFrame]:
    """Per class, its most counted features (or its first, without counts) with what each answer rests on."""
    top: dict[str, pd.DataFrame] = {}
    columns = list(TOP_COLUMNS)
    for name in REPORT_CLASSES["join"]:
        rows = frame[frame["report_class"] == name]
        if with_counts:
            rows = rows.sort_values("counts", ascending=False, kind="stable", na_position="last")
        top[name] = rows.head(TOP)[columns].reset_index(drop=True)
    return top


def join(
    api: API,
    a: Any,
    b: Any,
    *,
    to_release: int | None = None,
    to_database: str | None = None,
    from_release_a: int | ReleaseRange | str | None = "infer",
    from_release_b: int | ReleaseRange | str | None = "infer",
    counts_a: Iterable[float] | None = None,
    counts_b: Iterable[float] | None = None,
) -> JoinReport:
    """Join two gene lists through identifier history and by every exact method, with the report of both.

    The function behind :py:meth:`idtrack.API.join`. Each list is read by :py:func:`idtrack.report.read_list` and
    carried to the target release; the target is that of the first list's conversions (the graph's snapshot release
    for an empty list).

    Args:
        api: The API with the graph.
        a: The first list: a :py:class:`idtrack.results.GeneList` as it is, or anything
            :py:func:`idtrack.lists.read_gene_list` reads (a file, a 10x matrix folder, a table or a sequence of
            identifiers).
        b: The second list, likewise.
        to_release: The target release; ``None`` means the graph's snapshot release.
        to_database: The database of the column ``target``; ``None`` means Ensembl gene ids. It never changes which
            features are joined.
        from_release_a: Where the first list is read: ``"infer"`` (dated from its own identifiers), a release, a range,
            or ``None`` (each identifier where the graph holds it).
        from_release_b: Where the second list is read, likewise.
        counts_a: The first list's counts, one number per feature; ``None`` means those the list was read with (a 10x
            matrix folder), if any.
        counts_b: The second list's counts, likewise.

    Returns:
        JoinReport: The table (one row per feature of either list: ``side``, ``position``, ``written_symbol``, the
        standard columns, then :py:data:`JOIN_COLUMNS`), the summary (JSON data: ``sides``, ``to_release``,
        ``to_database``, ``with_counts``, ``classes``, ``routes``, ``restored``, ``methods`` and ``genes``), the
        :py:data:`TOP` most counted features of each class (``top``), and the provenance.

    Raises:
        idtrack.errors.InvalidArgumentError: For a list given as an empty string, or counts whose number differs from
            the list's features.
        idtrack.errors.ArgumentTypeError: For counts that are not a sequence of numbers.
        idtrack.errors.InputError: For a list :py:func:`idtrack.lists.read_gene_list` cannot read, or a release or
            database :py:meth:`idtrack.API.convert_many` refuses.
        idtrack.errors.IntegrityError: For a class outside ``REPORT_CLASSES["join"]`` (a fault of the package).
    """
    import pandas as pd

    lists = {"a": _gene_list(a, "a"), "b": _gene_list(b, "b")}
    counts = {"a": _counts(counts_a, lists["a"], "counts_a"), "b": _counts(counts_b, lists["b"], "counts_b")}
    given = {"a": from_release_a, "b": from_release_b}
    tables = {
        name: report.read_list(api, lists[name].identifiers, given[name], to_release, to_database) for name in _SIDES
    }
    target = tables["a"][0].to_release if len(tables["a"]) else int(api.graph.snapshot_release)
    sides = {name: _Side(api, lists[name], counts[name], tables[name]) for name in _SIDES}
    frames = {}
    for name, other in (("a", "b"), ("b", "a")):
        symbols = authority_symbols(api, tables[name])
        frames[name] = _table(api, sides[name], sides[other], name, symbols)
    with_counts = {name: counts[name] is not None for name in _SIDES}
    for frame in frames.values():
        report.check_classes("join", frame["report_class"])
    summary_sides = {name: _side_summary(sides[name], tables[name], given[name]) for name in _SIDES}
    database = tables["a"].provenance.options.get("to_database") if tables["a"].provenance is not None else None
    summary: dict[str, Any] = {
        "sides": summary_sides,
        "to_release": target,
        "to_database": database,
        "with_counts": any(with_counts.values()),
        "classes": {
            name: report.counted(
                frames[name], "report_class", REPORT_CLASSES["join"], "counts" if with_counts[name] else None
            )
            for name in _SIDES
        },
        "routes": {
            name: report.counted(
                frames[name][frames[name]["status"].isin(("converted", "no_target"))],
                "route",
                ROUTES,
                "counts" if with_counts[name] else None,
            )
            for name in _SIDES
        },
        "restored": {
            name: report.counted(
                frames[name][frames[name]["report_class"] == "restored"],
                "route",
                ROUTES,
                "counts" if with_counts[name] else None,
            )
            for name in _SIDES
        },
        "methods": _methods(frames, with_counts),
        "genes": {
            "a": len(set().union(*sides["a"].genes)) if sides["a"].genes else 0,
            "b": len(set().union(*sides["b"].genes)) if sides["b"].genes else 0,
            "both": (
                len(set().union(*sides["a"].genes) & set().union(*sides["b"].genes))
                if sides["a"].genes and sides["b"].genes
                else 0
            ),
        },
    }
    table = pd.concat([frames["a"], frames["b"]], ignore_index=True)
    options = {
        "to_release": target,
        "to_database": database,
        "inference": True,
        **{f"from_release_{name}": summary_sides[name]["from_release"] for name in _SIDES},
        **{f"read_at_{name}": summary_sides[name]["read_at"] for name in _SIDES},
        **{f"dating_{name}": summary_sides[name]["dating"] for name in _SIDES},
    }
    return JoinReport(
        table=table,
        summary=summary,
        top=_top(table, summary["with_counts"]),
        provenance=api.provenance(options),
    )


__all__ = ["JOIN_COLUMNS", "NUMBER_COLUMNS", "TABLE_COLUMNS", "TOP", "TOP_COLUMNS", "join"]

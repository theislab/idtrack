"""A whole-release table: what became of every gene id of one release at another.

:py:func:`crosswalk` lists the gene ids (without version) active at an earlier release, by default those not active
at the later one, converts each from the earlier release to the later (:py:meth:`idtrack.API.convert_many`, read at
the earlier release as given) and gives each its class (:py:func:`idtrack.report.crosswalk_class`), a function of the
conversion's fields:

=========================== =============================================================================================
class                       the conversion
=========================== =============================================================================================
``same``                    one gene, decided by Ensembl's record: the id itself (only with ``all_ids``)
``replaced``                one gene, decided by the record: another id, not active at the earlier release
``merged_into_present``     one gene, decided by the record: an id already active at the earlier release
``split``                   a tie, where Ensembl's record spoke first and names several genes
``restored_by_transcript``  one gene, decided by the content: the gene that holds the transcripts, where the record ends
``inferred``                one gene, decided by the identical place or by a shared identifier (``inferred_by``)
``retired``                 no gene at the later release
``tie``                     any other tie (the first exception; the content or the place naming several genes)
``error``                   the conversion raised (an exceeded budget; the row's ``notes`` say so)
=========================== =============================================================================================

The table carries the conversion's own words beside the class (``status``, ``route``, ``decided_by``,
``agreement``, ``class``, ``record_answer``), so that a reader checks the class against them, and Ensembl's scores
as they are: the scores of the events of the record's rows, listed, never multiplied.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

from idtrack import ids, report
from idtrack.graph.graph import TheGraph
from idtrack.results import EVIDENCE_KINDS, ConversionResult, Crosswalk

if TYPE_CHECKING:
    from idtrack.api import API

#: The columns of a crosswalk, in order: column to content.
CROSSWALK_COLUMNS: dict[str, str] = {
    "old_id": "The gene id of the earlier release, without version.",
    "old_version": "Its version active at the earlier release (several, joined by ``;``, where several are).",
    "old_symbol": "The organism's name authority's symbol of the gene at the earlier release (empty where none).",
    "old_release": "The earlier release.",
    "new_release": "The later release.",
    "report_class": "The class, a key of ``REPORT_CLASSES['crosswalk']`` (:py:func:`idtrack.report.crosswalk_class`).",
    "new_ids": "The genes of the answer at the later release, with version, joined by ``;``.",
    "new_symbols": "Their authority symbols at the later release, in the same order (empty where a gene has none).",
    "new_at_old_release": (
        "For each gene of the answer, in the same order, whether its id was already active at the earlier release "
        "(``yes``/``no``)."
    ),
    "status": "The conversion's status (:py:data:`idtrack.results.STATUSES`).",
    "route": "What the answer rests on (:py:data:`idtrack.results.ROUTES`).",
    "decided_by": "The kind of statement that decided the answer (:py:data:`idtrack.results.DECIDED_BY`).",
    "inferred_by": "For the class ``inferred``: ``place`` (the identical place) or ``shared_identifier``.",
    "agreement": "How many independent origins agree on it (:py:data:`idtrack.results.AGREEMENTS`).",
    "class": "The answer's class label (:py:func:`idtrack.results.class_of`).",
    "record_answer": "What Ensembl's gene record alone gives, joined by ``;``.",
    "links": "The kinds of evidence that name the answer's genes (:py:data:`idtrack.results.EVIDENCE_KINDS`), the "
    "strongest first, joined by ``;``.",
    "ensembl_scores": (
        "Per gene of the answer, the scores Ensembl gave the events of its record's rows, in order, joined by ``,`` "
        "(``-`` for an event without a score); genes joined by ``;``. Listed as Ensembl gave them, never multiplied."
    ),
    "place": (
        "Per gene of the answer, how near its place at the later release is to the old gene's at the earlier "
        "(:py:data:`idtrack.results.PLACE_CLASSES`; empty where nothing compares them), joined by ``;``."
    ),
    "path": "What the answer rests on, in one line (:py:func:`idtrack.report.path_line`).",
    "notes": "The codes of the conversion's notes, joined by ``;``.",
}


#: Per graph, every gene version with its stable id and the releases it is active at (a bit mask), read once: a
#: crosswalk of many pairs reads the graph's gene versions once, not twice per pair.
_GENE_VERSIONS: weakref.WeakKeyDictionary[TheGraph, tuple[tuple[str, str, int], ...]] = weakref.WeakKeyDictionary()


#: The columns of a crosswalk that hold numbers, with their dtype; every other column holds text.
NUMBER_COLUMNS: dict[str, str] = {"old_release": "int64", "new_release": "int64"}


def _gene_versions(graph: TheGraph) -> tuple[tuple[str, str, int], ...]:
    """Return ``(stable id, version node, mask of the releases it is active at)`` of every gene version of a graph."""
    found = _GENE_VERSIONS.get(graph)
    if found is None:
        rows = []
        for node in graph.nodes:
            if graph.node_type(node) != ids.GENE:
                continue
            stable_id, version = ids.split(node)
            if version not in ids.SENTINEL_VERSIONS:
                rows.append((stable_id, node, graph.active_releases(node).mask))
        found = _GENE_VERSIONS[graph] = tuple(sorted(rows))
    return found


def gene_ids_at(api: API, release: int) -> dict[str, tuple[str, ...]]:
    """Return every gene id active at a release, without version, with its versions active there.

    Args:
        api: The API.
        release: A release of the graph.

    Returns:
        dict[str, tuple[str, ...]]: Gene id to its versions (``<id>.<version>``), ascending by id.
    """
    found: dict[str, list[str]] = {}
    for stable_id, node, mask in _gene_versions(api.graph):
        if mask >> release & 1:
            found.setdefault(stable_id, []).append(node)
    return {stable_id: tuple(found[stable_id]) for stable_id in found}


def _scores(result: ConversionResult, gene: str) -> str:
    events = [e for row in result.evidence_of(gene) if row.kind == "gene_record" for e in row.events]
    return ",".join("-" if e[4] is None else f"{e[4]:g}" for e in events)


def _links(result: ConversionResult) -> str:
    kinds = {link for candidate in result.best for link in candidate.links}
    return report.joined(kind for kind in EVIDENCE_KINDS if kind in kinds)


def crosswalk(api: API, from_release: int, to_release: int, *, all_ids: bool = False) -> Crosswalk:
    """Convert every gene id of one release to another, each with its class. See :py:meth:`idtrack.API.crosswalk`.

    The ids are read at *from_release* as given (:py:meth:`idtrack.API.convert_many`), in ascending order of id; a
    *from_release* later than *to_release* walks the history backwards.

    Args:
        api: The API with the graph.
        from_release: The release of the old ids: a release of the graph (:py:meth:`idtrack.API.crosswalk` checks it).
        to_release: The release they are carried to, likewise.
        all_ids: Every gene id active at *from_release*; ``False`` (default): only those not active at *to_release*.

    Returns:
        Crosswalk: The table (:py:data:`CROSSWALK_COLUMNS`, one row per gene id) and its provenance.

    Raises:
        idtrack.errors.IntegrityError: For a class outside ``REPORT_CLASSES["crosswalk"]`` (a fault of the package).
    """
    import pandas as pd

    old = gene_ids_at(api, from_release)
    new = set(gene_ids_at(api, to_release)) if not all_ids else set()
    asked = [stable_id for stable_id in old if all_ids or stable_id not in new]
    table = api.convert_many(asked, from_release, to_release)
    old_versions = [version for stable_id in asked for version in old[stable_id]]
    old_symbols = report.symbols_of(api, old_versions, from_release)
    new_symbols = report.symbols_of(api, (gene for result in table for gene in result.genes), to_release)
    rows = []
    for stable_id, result in zip(asked, table):
        genes = result.genes
        present = {gene: ids.split(gene)[0] in old for gene in genes}
        klass = report.crosswalk_class(result, stable_id, present)
        nodes = old[stable_id]
        places = []
        for gene in genes:
            found = [api.graph.place_class(node, from_release, gene, to_release) for node in nodes]
            places.append(next((p for p in found if p is not None), "") if found else "")
        rows.append(
            {
                "old_id": stable_id,
                "old_version": report.joined(ids.split(node)[1] for node in nodes),
                "old_symbol": report.joined(
                    dict.fromkeys(old_symbols.get(node, "") for node in nodes if node in old_symbols)
                ),
                "old_release": from_release,
                "new_release": to_release,
                "report_class": klass,
                "new_ids": report.joined(genes),
                "new_symbols": report.joined(new_symbols.get(gene, "") for gene in genes),
                "new_at_old_release": report.joined("yes" if present[gene] else "no" for gene in genes),
                "status": result.status,
                "route": result.route or "",
                "decided_by": result.decided_by or "",
                "inferred_by": result.decided_by if klass == "inferred" and result.decided_by else "",
                "agreement": result.agreement or "",
                "class": result.answer_class or "",
                "record_answer": report.joined(result.record_answer or ()),
                "links": _links(result),
                "ensembl_scores": report.joined(_scores(result, gene) for gene in genes),
                "place": report.joined(places),
                "path": report.path_line(result),
                "notes": report.joined(result.note_codes()),
            }
        )
    frame: pd.DataFrame = pd.DataFrame(rows, columns=list(CROSSWALK_COLUMNS))
    frame = frame.astype({column: "str" for column in CROSSWALK_COLUMNS if column not in NUMBER_COLUMNS})
    report.check_classes("crosswalk", frame["report_class"])
    options = {"from_release": from_release, "to_release": to_release, "all_ids": all_ids, "inference": True}
    return Crosswalk(table=frame, provenance=api.provenance(options))


__all__ = ["CROSSWALK_COLUMNS", "NUMBER_COLUMNS", "crosswalk", "gene_ids_at"]

"""The records of other databases: the records of the gene read that the genes another kind names hold.

A record of another database (a naming committee's record, an NCBI gene, a protein or transcript entry, a family's
accession) attached to the gene read at the release read (:py:meth:`idtrack.TheGraph.keys_of`) is looked up on the genes
another kind of statement names at the target release. The rows (``record_key``) travel with an answer as evidence and
decide nothing: they never vote, name no gene, separate nothing and count in no agreement.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from idtrack.results import EvidenceRow

if TYPE_CHECKING:
    from idtrack.graph.graph import TheGraph


def held_by(graph: TheGraph, gene: str, read_release: int, target: int, genes: set[str]) -> tuple[EvidenceRow, ...]:
    """Read the records of a gene read that given genes hold at the target release: rows of evidence on them only.

    The records the gene read held at the release read (:py:meth:`idtrack.TheGraph.keys_of`) that each given gene holds
    at the target release; a record no given gene holds there gives no row, and no record is walked from another
    release (the rows travel with genes another kind names and decide nothing).

    Args:
        graph: The graph.
        gene: The gene read.
        read_release: The release read.
        target: The target release.
        genes: The genes of the target release the rows may name.

    Returns:
        tuple[EvidenceRow, ...]: One row per gene that holds a record of the gene read, ordered by gene; never voting.
    """
    read = {f"{key.database}:{key.accession}" for key in graph.keys_of(gene, read_release, own=False)}
    rows: list[EvidenceRow] = []
    if not read:
        return ()
    for held in sorted(genes):
        objects = sorted(read & {f"{key.database}:{key.accession}" for key in graph.keys_of(held, target, own=False)})
        if not objects:
            continue
        rows.append(
            EvidenceRow(
                kind="record_key",
                entry_gene=gene,
                gene=held,
                objects=tuple(objects),
                events=(),
                read_release=read_release,
                held_release=target,
                votes=False,
            )
        )
    return tuple(rows)


__all__ = ["held_by"]

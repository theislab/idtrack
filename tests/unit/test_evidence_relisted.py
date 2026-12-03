"""A row of evidence is found again when the record reached its gene in an earlier part of the gene's life.

Ensembl retires a gene version at times and lists the same version again later. A gene reached through an identifier
two genes carried is checked by :py:meth:`idtrack.API.verify_evidence`: the identifier is carried by a gene whose
record leads to the gene named. Where the record reaches that version before its retirement, the version listed again
at the target release is the one the record reached; a gene that no carrier's record ever reaches is still refused.
"""

from __future__ import annotations

from idtrack import API
from idtrack.engine import evidence
from idtrack.results import EvidenceRow
from tests.unit.test_track import GraphBuilder


def _relisted() -> GraphBuilder:
    """A read at 1-3 and C at 4-6 carry one identifier; C's record leads to B, retired after 8 and listed again at 11."""
    builder = GraphBuilder(range(1, 13))
    builder.gene("A", [(1, 1, 3)]).gene("C", [(1, 4, 6)]).gene("B", [(1, 7, 8), (1, 11, 12)]).gene("D", [(1, 1, 12)])
    builder.event("C.1", "B.1", 6, 1.0)
    builder.xref("X", "A.1", "EntrezGene", range(1, 4)).xref("X", "C.1", "EntrezGene", range(4, 7))
    return builder


def test_a_shared_identifier_row_to_a_version_listed_again_is_found():
    """The gene reached through the identifier is the version the carrier's record led to before its retirement."""
    api = API(_relisted().graph)
    result = api.convert("A.1", from_release=1, to_release=12)
    assert result.genes == ("B.1",) and result.decided_by == "shared_identifier"
    assert [row.kind for row in result.evidence] == ["shared_identifier"]
    assert api.verify_evidence(result) == ()


def test_a_shared_identifier_row_to_a_gene_no_carrier_s_record_reaches_is_refused():
    """The same row naming a gene listed at the target that no carrier's record ever reaches is not found."""
    api = API(_relisted().graph)
    result = api.convert("A.1", from_release=1, to_release=12)
    (row,) = result.evidence
    wrong = EvidenceRow(
        kind=row.kind,
        entry_gene=row.entry_gene,
        gene="D.1",
        objects=row.objects,
        events=row.events,
        read_release=row.read_release,
        held_release=row.held_release,
        votes=row.votes,
    )
    assert evidence._check_row(api.graph, wrong) == (
        "no identifier is carried by the gene or a gene whose record leads to it"
    )

"""The choices of the engine that a measured comparison sets, each at its value.

Each constant is one choice between readings of the evidence that the engine's rules leave to a measurement, named by
the comparison of the benchmark repository that measures it. Where a choice holds only for a relation of the two
assemblies (one assembly serves both releases; two, joined by Ensembl's published mapping; two that no mapping joins:
:py:data:`idtrack.results.ASSEMBLY_RELATIONS`), the relations it holds for are a constant beside it, read from the
conversion's ``assembly_relation``. A value changes only with a new version of IDTrack, and only by the comparison
named. Nothing else in the engine refers to a comparison.
"""

from __future__ import annotations

#: The first exception: an id still listed at the target release, read at a release given, whose transcripts of the
#: release read another gene holds strictly more of than the id does. ``"tie"``: the answer is a tie of the id and
#: that gene, each with its evidence, the record's answer the id itself; ``"record"``: the id stands; ``"content"``:
#: the other gene. Elsewhere, and outside :py:data:`FIRST_EXCEPTION_RELATIONS`, the id stands; the note
#: ``id_kept_content_moved`` says so in every relation. Set by the comparison "an id whose transcripts moved".
FIRST_EXCEPTION: str = "tie"

#: The relations of the assemblies in which the first exception holds: one assembly.
FIRST_EXCEPTION_RELATIONS: frozenset[str] = frozenset({"same"})

#: The second exception: where the content and a second origin (the place, or the keys) name one gene and the record
#: names another, the second origin decides. Not in force: the record's gene stands, contested. Set by the comparison
#: "content and a second origin against the record".
D2_ANSWERS: bool = False

#: The third exception: where the identical place and the keys together name a gene the record does not, it is the
#: answer. Not in force: it is listed beside the answer with the note ``gene_at_old_place``. Set by the comparison "the
#: gene at the old place against the record".
D3_ANSWERS: bool = False

#: Content is read at the holders of the transcripts at the target release (``True``), not at the first gene that held
#: them after the gene read. Set by the comparison "the holder at the target against the first holder".
HOLDER_AT_TARGET: bool = True

#: Where the record names several genes, the content (the genes among them that hold the most of the gene read's
#: transcripts) separates them. No: the content is an evidence row and counts in the agreement. Set by the comparison
#: "content as a separator of recorded successors".
CONTENT_SEPARATES: bool = False

#: Where a kind names several genes, the nearest place (identical; else each covering at least half of the other; else
#: any overlap on the strand) separates them, in the relations of :py:data:`PLACE_RELATIONS`. Set by the comparison
#: "nearest place as a separator of recorded successors".
NEAREST_PLACE_SEPARATES: bool = True

#: The relations of the assemblies in which two places can be compared, and every rule of place holds: one assembly,
#: or two joined by Ensembl's published mapping.
PLACE_RELATIONS: frozenset[str] = frozenset({"same", "chain"})

#: Where, among the genes a kind names, the content selects one and the nearest place another: ``"tie"`` (both, the
#: place's gene listed first) or ``"content"`` or ``"place"``. Set by the comparison "content and the nearest place
#: differ".
WHERE_CONTENT_AND_PLACE_DIFFER: str = "tie"

#: Where nothing else separates the branches of one fork, the branch of the unique highest score is the answer. No:
#: Ensembl's score orders the listing inside the tie and chooses nothing. Set by the comparison "Ensembl's score".
FORK_SCORE_CHOOSES: bool = False

#: Where the record and the content are silent, a gene at the identical place answers, in the relations of
#: :py:data:`PLACE_RELATIONS`. Set by the comparison "identical place where record and content are silent".
IDENTICAL_PLACE_DECIDES: bool = True

#: Where every kind of statement is silent, a link through an identifier two genes carried answers, as the last kind.
#: Set by the comparison "shared identifiers".
SHARED_IDENTIFIER_KIND: bool = True

__all__ = [
    "CONTENT_SEPARATES",
    "D2_ANSWERS",
    "D3_ANSWERS",
    "FIRST_EXCEPTION",
    "FIRST_EXCEPTION_RELATIONS",
    "FORK_SCORE_CHOOSES",
    "HOLDER_AT_TARGET",
    "IDENTICAL_PLACE_DECIDES",
    "NEAREST_PLACE_SEPARATES",
    "PLACE_RELATIONS",
    "SHARED_IDENTIFIER_KIND",
    "WHERE_CONTENT_AND_PLACE_DIFFER",
]

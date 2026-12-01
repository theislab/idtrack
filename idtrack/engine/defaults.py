"""The choices of the engine that a measured comparison may change, each at its default.

Each constant is one choice between two readings of the evidence that the engine's rules leave to a measurement; its
value here is the default, written before any measurement was read, and the comment names the comparison of the
benchmark repository that sets it (the contests T1 to T8 of its documentation). A value changes only with a new version
of IDTrack, and only by the comparison named. Nothing else in the engine refers to a comparison.
"""

from __future__ import annotations

#: Rule D1: where Ensembl's gene record names one gene and another gene holds strictly more of the transcripts the gene
#: read had at the release read, within one assembly and with a release given, the answer is that other gene. Default:
#: no; the record's gene stands and the note says so. Set by contest T1.
D1_ANSWERS: bool = False

#: Rule D2: where the content and a second origin (the place, or the keys) name one gene and the record names another,
#: the second origin decides. Default: no; the record's gene stands, contested. Set by contest T7.
D2_ANSWERS: bool = False

#: Rule D3: where the identical place and the keys together name a gene the record does not, it is the answer. Default:
#: no; it is listed beside the answer with the note ``gene_at_old_place``. Set by contest T8.
D3_ANSWERS: bool = False

#: Content is read at the holders of the transcripts at the target release (``True``), not at the first gene that held
#: them after the gene read. Default: at the target. Set by contest T2.
HOLDER_AT_TARGET: bool = True

#: Where, among the genes a kind names, the content names one and the nearest place another: ``"tie"`` (both) or
#: ``"content"``. Default: a tie. Set by contest T3.
WHERE_CONTENT_AND_PLACE_DIFFER: str = "tie"

#: Where nothing else separates the branches of one fork, the branch of the unique highest score is the answer. Default:
#: no; Ensembl's score orders the listing inside the tie and chooses nothing. Set by contest T4.
FORK_SCORE_CHOOSES: bool = False

#: Where the record and the content are silent, a gene at the identical place answers. Default: yes. Set by contest T6.
IDENTICAL_PLACE_DECIDES: bool = True

#: Where every kind of statement is silent, a link through an identifier two genes carried answers, as the last kind.
#: Default: yes, for one more release. Set by contest T5.
SHARED_IDENTIFIER_KIND: bool = True

__all__ = [
    "D1_ANSWERS",
    "D2_ANSWERS",
    "D3_ANSWERS",
    "FORK_SCORE_CHOOSES",
    "HOLDER_AT_TARGET",
    "IDENTICAL_PLACE_DECIDES",
    "SHARED_IDENTIFIER_KIND",
    "WHERE_CONTENT_AND_PLACE_DIFFER",
]

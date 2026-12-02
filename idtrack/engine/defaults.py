"""The choices of the engine that a measured comparison sets, each at its value.

Each constant is one choice between readings of the evidence that the engine's rules leave to a measurement. Its value
is the word of a contest of the benchmark repository, idtrack-reproducibility: the step
``idtrack-repro experiments run contests --only contests`` of its experiment ``contests`` writes one file per contest
and relation of the assemblies, ``results/experiments/contests/<label>/outcomes/<contest>_<same|chain|none>.tsv``, and
each file records the word, the judges, the command, the benchmark repository's commit and the tree of IDTrack it
judged. Each constant below names its contest. Where a choice holds only for some relations of the two assemblies (one
assembly serves both releases, two joined by Ensembl's published mapping, two that no mapping joins:
:py:data:`idtrack.results.ASSEMBLY_RELATIONS`), the relations it holds for are a constant beside it, read from the
conversion's ``assembly_relation``. A value changes only with a new version of IDTrack, and only by its contest.
Nothing else in the engine refers to a contest.
"""

from __future__ import annotations

#: The first exception, an id still listed at the target release, read at a release given, whose transcripts of the
#: release read another gene holds strictly more of than the id does. ``"tie"``: the answer is a tie of the id and
#: that gene, each with its evidence, the id first; ``"record"``: the id stands; ``"content"``: the other gene. Outside
#: :py:data:`FIRST_EXCEPTION_RELATIONS` the id stands; the note ``id_kept_content_moved`` says so in every relation.
#: Contest ``first_exception``.
FIRST_EXCEPTION: str = "tie"

#: The relations of the assemblies in which the first exception holds, one assembly (contest ``first_exception``:
#: ``record`` through a chain and with no chain).
FIRST_EXCEPTION_RELATIONS: frozenset[str] = frozenset({"same"})

#: Content answers with a holder of another stable id that lies apart from the gene read (the places are compared, in
#: the relations of :py:data:`PLACE_RELATIONS`, and share no base: the class ``apart`` of
#: :py:meth:`idtrack.TheGraph.place_class`). No: such a holder is a candidate whose row does not vote, and the answer is
#: what the statements below give, or none; a transcript id found under a gene elsewhere was reused or moved. The gene
#: read's own id, which the record names, holds its transcripts wherever it lies. Where the places cannot be compared,
#: content answers as before. Measurement "content where the record is silent, by the place of content's gene" of the
#: contests experiment.
CONTENT_HOLDER_APART_VOTES: bool = False

#: Content against a retired record, where the id read is no longer listed, the record names one gene and the
#: transcripts of the gene read strictly more another. ``"record"``: the record's gene stands, contested, the other a
#: candidate (the note ``record_contradicted``); ``"tie"``; ``"content"``. Contest ``content_against_retired_record``.
CONTENT_AGAINST_RETIRED_RECORD: str = "record"

#: The second exception, where the content and a second origin (the place, or the keys) name one gene and the record
#: names another, the second origin decides. Not in force: the record's gene stands, contested. Contest
#: ``second_origin_against_record``.
D2_ANSWERS: bool = False

#: The third exception, where the identical place and the keys together name a gene the record does not, it is the
#: answer. Not in force: the record's one successor stands, and the gene at the old place is listed beside it
#: (``gene_at_old_place``). Contest ``record_one_successor``.
D3_ANSWERS: bool = False

#: Content is read at the holders of the transcripts at the target release (``True``), not at the first gene that held
#: them after the gene read. Contest ``first_holder``.
HOLDER_AT_TARGET: bool = True

#: Where the record names several genes, the content (the genes among them that hold the most of the gene read's
#: transcripts) separates them. No: the content is an evidence row and counts in the agreement. Contest
#: ``content_as_separator``.
CONTENT_SEPARATES: bool = False

#: Where a kind names several genes, the nearest place (identical; else each covering at least half of the other; else
#: any overlap on the strand) separates them. No: the rows of nearest place stay on every candidate and count in the
#: agreement. The contests experiment measured it a separator where places can be compared; an organism held out,
#: judged against a line written before, failed it, and the rule is withdrawn in every relation. Contest
#: ``nearest_place_as_separator``.
NEAREST_PLACE_SEPARATES: bool = False

#: Where a kind names several genes, the keys (the genes among them the most of the gene read's records of other
#: databases name) separate them. No: measured a separator on the open organisms, it did not hold on the organism
#: held out. Contest ``keys_as_separator``.
KEYS_SEPARATE: bool = False

#: Where the record, the content and the identical place are silent, the keys answer, before a shared identifier (a
#: kind of rule A). No: the keys do not replace the released links through a shared identifier, which stay the last
#: kind. Without it the keys name no gene: their rows are evidence on the genes another kind names, they never vote,
#: and no dissent of theirs marks an answer contested. Contest ``keys_against_shared_identifiers`` (the released links
#: are kept).
KEYS_ARE_A_KIND: bool = False

#: The keys count in the agreement of an answer as the origin ``attachment``. No: the keys decide nothing in this
#: version, and a record that names another gene marks no answer contested; no rule of which records may decide is
#: built (contests ``keys_as_separator`` and ``keys_against_shared_identifiers``).
KEYS_IN_AGREEMENT: bool = False

#: The relations of the assemblies in which two places can be compared, and every rule of place holds, one assembly
#: or two joined by Ensembl's published mapping (contest ``identical_place``: with no chain a place cannot speak).
PLACE_RELATIONS: frozenset[str] = frozenset({"same", "chain"})

#: Where, among the genes a kind names, the content selects one and the nearest place another, while both separate:
#: ``"tie"`` (both, the place's gene listed first) or ``"content"`` or ``"place"``. Contest
#: ``content_and_place_differ`` (it cannot arise while neither separates).
WHERE_CONTENT_AND_PLACE_DIFFER: str = "tie"

#: Where nothing else separates the branches of one fork, the branch of the unique highest score is the answer. No:
#: Ensembl's score orders the listing inside the tie and chooses nothing. Contest ``top_score``.
FORK_SCORE_CHOOSES: bool = False

#: Where the record and the content are silent, a gene at the identical place answers, in the relations of
#: :py:data:`PLACE_RELATIONS`. Contest ``identical_place``.
IDENTICAL_PLACE_DECIDES: bool = True

#: Where every kind of statement is silent, a link through an identifier two genes carried answers, as the last kind.
#: Contest ``keys_against_shared_identifiers``.
SHARED_IDENTIFIER_KIND: bool = True

__all__ = [
    "CONTENT_AGAINST_RETIRED_RECORD",
    "CONTENT_HOLDER_APART_VOTES",
    "CONTENT_SEPARATES",
    "D2_ANSWERS",
    "D3_ANSWERS",
    "FIRST_EXCEPTION",
    "FIRST_EXCEPTION_RELATIONS",
    "FORK_SCORE_CHOOSES",
    "HOLDER_AT_TARGET",
    "IDENTICAL_PLACE_DECIDES",
    "KEYS_ARE_A_KIND",
    "KEYS_IN_AGREEMENT",
    "KEYS_SEPARATE",
    "NEAREST_PLACE_SEPARATES",
    "PLACE_RELATIONS",
    "SHARED_IDENTIFIER_KIND",
    "WHERE_CONTENT_AND_PLACE_DIFFER",
]

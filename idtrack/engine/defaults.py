"""The guards and sets of the engine's rules that a measured comparison sets, each at its value.

Each constant parametrises a rule in force: a set of the relations of the assemblies a rule holds in (one assembly
serves both releases, two joined by Ensembl's published mapping, two that no mapping joins:
:py:data:`idtrack.results.ASSEMBLY_RELATIONS`, read from the conversion's ``assembly_relation``), a set of classes, or a
guard of one rule. Its value is the word of a contest of the benchmark repository, idtrack-reproducibility: the step
``idtrack-repro experiments run contests --only contests`` of its experiment ``contests`` writes one file per contest
and relation, ``results/experiments/contests/<label>/outcomes/<contest>_<same|chain|none>.tsv``, with the word, the
judges, the command, the benchmark repository's commit and the tree of IDTrack it judged. Each constant names its
contest, or says that none measures it. A value changes only with a new version of IDTrack, and only by its contest.
"""

from __future__ import annotations

#: The relations of the assemblies in which the first exception makes a tie of the id and the gene that holds more of
#: its transcripts (one assembly), and in which the note ``record_contradicted`` is given. Elsewhere the id stands; the
#: note ``id_kept_content_moved`` is given in every relation. Contest ``first_exception``.
FIRST_EXCEPTION_RELATIONS: frozenset[str] = frozenset({"same"})

#: The relations of the assemblies in which two places are compared and every rule of place holds: one assembly, or
#: two joined by Ensembl's published mapping. Contest ``identical_place``.
PLACE_RELATIONS: frozenset[str] = frozenset({"same", "chain"})

#: Whether a holder of another stable id that lies apart from the gene read (the class ``apart`` of
#: :py:meth:`idtrack.TheGraph.place_class`, in the relations of :py:data:`PLACE_RELATIONS`) votes in the content. It
#: does not: such a holder is a candidate whose row does not vote; a transcript id found under a gene elsewhere was
#: reused or moved. The gene read's own id holds its transcripts wherever it lies. Measurement "content where the
#: record is silent, by the place of content's gene" of the contests experiment.
CONTENT_HOLDER_APART_VOTES: bool = False

#: Whether a gene at the identical place answers where the record and the content are silent, in the relations of
#: :py:data:`PLACE_RELATIONS`. It does. Contest ``identical_place``.
IDENTICAL_PLACE_DECIDES: bool = True

#: Whether a link through an identifier two genes carried answers where every kind of statement is silent, as the last
#: kind. It does. Contest ``keys_against_shared_identifiers``.
SHARED_IDENTIFIER_KIND: bool = True

#: The classes of place (:py:data:`idtrack.results.PLACE_CLASSES`) of a gene that only overlaps or contains the gene
#: read's place and is listed as a candidate that never votes (rule F, the row ``part``): each place covers at least
#: half of the other. A gene that shares only a few bases with the gene read (a host gene, a neighbour on the strand) is
#: no candidate. No contest measures it.
PART_CLASSES: frozenset[str] = frozenset({"half"})

__all__ = [
    "CONTENT_HOLDER_APART_VOTES",
    "FIRST_EXCEPTION_RELATIONS",
    "IDENTICAL_PLACE_DECIDES",
    "PART_CLASSES",
    "PLACE_RELATIONS",
    "SHARED_IDENTIFIER_KIND",
]

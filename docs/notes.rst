.. _notes:

===================
What an Answer Says
===================

Every result of a conversion says what became of the identifier, in one word (``result.change``), and what a reader
should weigh, in sentences (``result.notes``). Both are made from the result's own fields (how the string was read,
the candidates, the path of each) and from the graph's look-ups of names (which genes a database gives a name at a
release, which ids a gene carries in a database): a sentence says nothing that these do not show. The rules are those
of :py:mod:`idtrack.notes`; the words are defined in the :doc:`glossary`.

.. code-block:: python

    >>> r = api.convert("NAA38", from_release=75, to_database="HGNC Symbol")
    >>> r.change, r.target
    ('reassigned', 'LSM8')
    >>> for note in r.notes:
    ...     print(note.tone, note.code)
    ...     print(note.text)
    warning name_now_another_gene
    NAA38 was read at 75 and followed with its gene to 115; at 115, HGNC Symbol gives NAA38 to ENSG00000183011.15 (not a candidate, holding it since 76) instead (ENSG00000128534.9 carries LSM8).
    fact lowest_score
    The lowest of Ensembl's mapping scores on the best answer's path is 0.766114, at 95→96.

Here ``api`` is :py:meth:`idtrack.API.load` of the human graph of Ensembl 115, as in every example of this page.


.. _notes-change:

What became of the identifier: ``change``
-----------------------------------------

One word per row (:py:data:`idtrack.results.CHANGES`), the first of this order that holds
(:py:data:`idtrack.notes.CHANGE_ORDER`), so that a table sorted by it shows first what a reader must see first:

.. list-table::
    :header-rows: 1
    :widths: 14 56 30

    * - ``change``
      - When
      - Example (human, to 115)
    * - ``reassigned``
      - The organism's name authority gives the string, at the target release, to a gene outside the best answer and
        to no gene of it (note ``name_now_another_gene``).
      - ``NAA38`` from 75: LSM8; HGNC gives NAA38 to ENSG00000183011 at 115.
    * - ``split``
      - Ensembl's record leads a gene the identifier was read as to genes of several stable ids at the target
        release: the genes of the record's rows of evidence (note ``split``).
      - ``HIST1H4A`` from 75: a tie of the 6 genes the record reaches from it.
    * - ``merged``
      - On the best answer's path Ensembl's history passes other genes into its lineage: walking forward, a merge
        into the later id; walking back, the other successors of a split (note ``merged``).
      - ``DHRS3`` from 75: ENSG00000272482 passed into it at 111→112.
    * - ``replaced``
      - The best answer is another stable id than the gene the identifier was read as (note ``replaced``).
      - ``ENSG00000161570`` from 75: ENSG00000271503 (CCL5).
    * - ``renamed``
      - The identifier was read as a name (an id of a label database, not a synonym), the best answer is the same
        gene, and at the target release the gene no longer carries the name in any label database (note
        ``renamed``).
      - ``GNB2L1`` from 75: ENSG00000204628, named RACK1 at 115.
    * - ``unchanged``
      - None of the above.
      - ``TP53``.
    * - ``retired``
      - No candidate: a gene was read and no link leads from it to a gene at the target release (note
        ``no_path_to_target``).
      - ``ENSG00000237683``, read at 75.

A result without a candidate and without a gene read (not found, an unknown version, an error, an identifier attached
to no gene) has no change (``None``). The candidates are the genes with an id in the database asked; with a database,
the genes reached without one are listed apart (``no_target_genes``) and do not count for ``split``.

.. code-block:: python

    >>> table = api.convert_many(["TP53", "GNB2L1", "NAA38", "HIST1H4A", "ENSG00000237683"], from_release=75)
    >>> {k: v for k, v in table.summary()["change"].items() if v}
    {'unchanged': 1, 'renamed': 1, 'reassigned': 1, 'split': 1, 'retired': 1}

Every word but ``unchanged`` and ``retired`` has its note, and a row can hold several of these classes at once
(``HIST1H4A`` from 75 is split, merged and replaced): ``change`` names the first, the notes name each.


.. _notes-notes:

What a reader should weigh: the notes
-------------------------------------

A note (:py:class:`idtrack.results.Note`) has a ``code`` of :py:data:`idtrack.results.NOTE_CODES`, its ``tone``
(``warning``: it changes how far the answer can be trusted; ``fact``: it says what happened), a ``text`` that names the
row's own identifiers, genes and releases, and the ``genes`` and ``releases`` it is about. A result lists first the
notes of its status (:py:data:`idtrack.results.STATUS_NOTE_CODES`, in that order: why there is no target, that the
identifier was read at another release than the one given, that a version was not judged), then its warnings, then
its facts. The command line prints the codes (``notes``); a table's ``note`` column holds the first warning's sentence
(or the first fact's).

Every note reads the best answer and the steps of its path. A conversion builds the path of every candidate for its
notes whether or not ``explain`` was asked, and leaves it out of the result where it was not: the answer is the same
either way (:ref:`known-costs` gives what building it costs).

The sentences below are those the examples return, cut where they name more genes.

Why there is no target, or another question was answered
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
    :header-rows: 1
    :widths: 22 8 25 45

    * - Code
      - Tone
      - Example
      - Its sentence
    * - ``not_in_graph``
      - fact
      - ``convert("ENSG00000000000")``
      - ENSG00000000000 is not an identifier of this graph at any release (48–115).
    * - ``unknown_version``
      - fact
      - ``convert("ENSG00000141510.3")``
      - ENSG00000141510.3 is written with a version this graph does not hold; it holds ENSG00000141510.4, ... and 13
        more.
    * - ``not_an_id_of_database``
      - fact
      - ``convert("ENSG00000141510", from_database="HGNC Symbol")``
      - ENSG00000141510 is an Ensembl id, not an id of HGNC Symbol.
    * - ``never_active``
      - fact
      - an Ensembl id whose versions are never active on an assembly that serves a release of the graph
      - <id> is in the graph but never active on the assemblies that serve 48–115.
    * - ``no_gene_at_start``
      - fact
      - an identifier attached, at the release read, to no gene
      - At release <r>, <identifier> is attached to no gene.
    * - ``no_path_to_target``
      - fact
      - ``convert("ENSG00000072444", from_release=75, inference=False)``
      - ENSG00000072444, read at 75, has no gene at 115: Ensembl's record leads from it to no gene there (inferred
        links were not allowed).
    * - ``no_id_in_final_database``
      - fact
      - ``convert("ENSG00000239945", to_database="HGNC Symbol")``
      - ENSG00000239945.1 has no id in HGNC Symbol at 115; the gene stands in.
    * - ``error``
      - warning
      - ``convert_many([None])``
      - The conversion of 'None' raised MissingValueError: `identifiers` holds a missing value (None), not an
        identifier.
    * - ``read_at_another_release``
      - warning
      - ``convert("ENSG00000242349", from_release=98)``
      - The graph does not hold ENSG00000242349 at release 98; it was read at 93, where it does, so the answer is what
        it meant there.
    * - ``version_not_judged``
      - fact
      - ``convert("P04637.2")``
      - The version 2 after P04637 was not judged: Ensembl's records hold only an edit counter of that database's
        entries, so the accession was read without it.

How the string was read
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
    :header-rows: 1
    :widths: 22 8 25 45

    * - Code
      - Tone
      - Example
      - Its sentence
    * - ``match_synonym``
      - warning
      - ``convert("GNB2L1")``
      - GNB2L1 was read as a synonym that HGNC Symbol records, not as a name or id of the gene itself.
    * - ``match_copy``
      - warning
      - ``convert_many(["SRF", "SRF.1"])``
      - SRF.1 was read as the copy of SRF, another item of the batch, with a suffix that single-cell tools append to
        make names unique.
    * - ``match_case``
      - warning
      - ``convert("tp53")``
      - tp53 matched TP53 only when letter case is ignored.
    * - ``match_separator``
      - warning
      - ``convert("HLA_A")``
      - HLA_A matched HLA-A only when '-', '_' and '.' are taken as one character.
    * - ``match_version_newer_than_graph``
      - warning
      - ``convert("ENSG00000141510.99")``
      - The version of ENSG00000141510.99 is newer than any the graph holds: it was read as ENSG00000141510.20, the
        latest version held.
    * - ``match_unicode``
      - fact
      - ``convert("ＴＰ５３")``
      - 'ＴＰ５３' was read as TP53 after a Unicode normalisation.
    * - ``match_punctuation``
      - fact
      - ``convert("TP53,")``
      - 'TP53,' was read as TP53, with its stray punctuation removed.
    * - ``match_par_y``
      - fact
      - ``convert("ENSG00000182378.14_PAR_Y")``
      - ENSG00000182378.14_PAR_Y, GENCODE's form of a gene's copy on the Y chromosome's pseudoautosomal region, was
        read as its gene.
    * - ``match_lrg``
      - fact
      - ``convert("LRG_321")``
      - LRG_321, an id of an LRG record, was read as the gene the record describes.
    * - ``bare_number``
      - warning
      - ``convert("1898")``
      - 1898 is a bare number, read in every database whose ids are numbers; the graph holds it last at release 52,
        as an id of Havana transcript, and read it there (no database holds it at 115), which may not be the database
        meant.
    * - ``number_read``
      - fact
      - ``convert("7157")``
      - 7157 is a bare number, read as an id of EntrezGene at release 115; a number is read in every database whose
        ids are numbers.

Other readings of the string
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each is a reading of ``result.other_readings`` (:ref:`reading-rules`, :ref:`reading-offered`), said in words. None
changes the answer.

.. list-table::
    :header-rows: 1
    :widths: 22 8 25 45

    * - Code
      - Tone
      - Example
      - Its sentence
    * - ``other_release``
      - warning
      - ``convert("MLL2")``
      - At releases 48–78, MLL2 is read as MLL2 (exact) and answers ENSG00000167548.18 (KMT2D), only part of the best
        answer; read without a release, it is read as it is at 115.
    * - ``other_release_same_gene``
      - fact
      - ``convert("RACK1", from_release=75)``
      - At releases 85–115, RACK1 is read as RACK1 (exact) and answers the same gene; it was read at 75, as given, and
        a list made then means the same.
    * - ``other_reading``
      - warning
      - ``convert("MCM2")``
      - MCM2 is also a synonym that HGNC Symbol records at 115 for ENSG00000166508.20 (MCM7), another gene than the
        name's; read as that synonym, it answers ENSG00000166508.20 (MCM7) (the name is the answer).
    * - ``also_read_same_step``
      - fact
      - a string that one step reads as several identifiers at one release (:ref:`reading-rules`)
      - <string> is also read as <identifier> (<match>) at the same step and release; its answer, <genes>, is ranked
        with the reading shown.
    * - ``spreadsheet_date``
      - warning
      - ``convert("1-Mar")``
      - 1-Mar is the form a spreadsheet gives MARCH1 when it reads it as a date; read as MARCH1, it answers
        ENSG00000145416.14 (MARCHF1) (reported beside the answer, never as it).
    * - ``greek_letter``
      - warning
      - ``convert("IL-1β")``
      - IL-1β holds a Greek letter; written with its Latin initial, as IL1B, it answers ENSG00000125538.12 (IL1B)
        (reported beside the answer, never as it).
    * - ``answers_differ_in_range``
      - warning
      - a reading at a range of releases whose releases answer differently (:py:func:`idtrack.notes.range_note`)
      - <identifier> answers differently inside the range read (at <releases> <genes>; ...): the answer is the tie of
        those genes.

What the answer is made of, and what became of the gene
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
    :header-rows: 1
    :widths: 22 8 25 45

    * - Code
      - Tone
      - Example
      - Its sentence
    * - ``tie``
      - warning
      - ``convert("MLL2")``
      - One note per gene of the tie: ENSG00000167548.18 (KMT2D), one of the 2 genes of the tie: HGNC Symbol gives
        MLL2 to it at 115; no evidence ranks it below the others. A gene of the record's set says what its rows show
        (pig ``convert("ENSSSCG00000010099", from_release=106)``): ENSSSCG00000052117.1, one of the 2 genes of the
        tie: it is reached from ENSSSCG00000010099.4 through Ensembl's history; it covers at least half of the old
        gene's place; it holds 3 of the 3 transcripts of release 106, which decides nothing (Ensembl's record names
        every gene of the tie).
    * - ``name_now_another_gene``
      - warning
      - ``convert("CAST")``
      - At 115, HGNC Symbol gives CAST to ENSG00000153113.25 (rank 2, holding it since 48), outside the best answer
        (ENSG00000310517.2 carries none); the candidates' evidence at that release (Ensembl's display name, then the
        databases that give the name) put the best answer first.
    * - ``name_elsewhere``
      - warning
      - ``convert("HLA-DRB3", from_release=70, to_release=70, to_database="HGNC Symbol")``
      - At 70, HLA-DRB3 is read through HGNC Symbol, NCBI gene (formerly Entrezgene) and UniProtKB Gene Name, but the
        best answer only through UniProtKB Gene Name, and no gene of it has the name from a name authority or as
        Ensembl's display name: HGNC Symbol and NCBI gene (formerly Entrezgene) give the name to other genes (the 14
        copies outside the reference sequence set apart).
    * - ``split``
      - warning
      - ``convert("HIST1H4A", from_release=75)``
      - Ensembl's record leads ENSG00000196176.7 (HIST1H4A), read at 75, to 6 genes at 115 (ENSG00000273542.3 (H4C12),
        ENSG00000274618.2 (H4C6), ENSG00000275126.2 (H4C13), ENSG00000276966.3 (H4C5) and 2 more); the answer is the
        tie of all of them.
    * - ``merged``
      - fact
      - ``convert("DHRS3", from_release=75)``
      - 1 other gene (ENSG00000272482.2) also passed into ENSG00000162496.10 at 111→112.
    * - ``replaced``
      - fact
      - ``convert("ENSG00000161570", from_release=75)``
      - ENSG00000161570.4 (CCL5), read at 75, is replaced at 115 by another gene id, ENSG00000271503.7 (CCL5), reached
        by Ensembl's history (75→76).
    * - ``renamed``
      - fact
      - ``convert("GNB2L1", from_release=75)``
      - GNB2L1 named ENSG00000204628.7 at 75; at 115 the gene no longer carries it and HGNC Symbol names it RACK1.
    * - ``outside_reference``
      - warning
      - ``convert("ENSG00000204513")``
      - At 115, ENSG00000279195.2, the best answer, lies outside the reference sequence (HG1342_HG2282_PATCH), on a
        haplotype, a patch or an alternative locus: the answer holds no gene of the reference sequence.
    * - ``read_as_copy``
      - fact
      - ``convert("ENSG00000288686", from_release=103)``
      - At 115, ENSG00000288686.1, the gene read's own id, is a copy of a gene of the answer (ENSG00000290840.2
        (XGY2)): it lies on a patch, a haplotype or an LRG record, or is the Y copy of a pseudoautosomal gene, and is
        set apart (alternative_locus_genes); the gene it copies answers.
    * - ``listed_as_copy``
      - fact
      - ``convert("LRG_7_g1")``
      - ENSG00000141837.24, the best answer, is also listed among the copies the result sets apart
        (alternative_locus_genes): code that drops the genes of that list drops the answer.

The links of the path
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
    :header-rows: 1
    :widths: 22 8 25 45

    * - Code
      - Tone
      - Example
      - Its sentence
    * - ``lowest_score``
      - fact
      - ``convert("GNB2L1", from_release=75)``
      - The lowest of Ensembl's mapping scores on the best answer's path is 0.98979, at 97→98.
    * - ``places_apart``
      - warning
      - ``convert("ENSG00000115934", from_release=61)``
      - At 61→62 Ensembl's history moves ENSG00000115934 to another place; the path follows Ensembl's record.
    * - ``history_places_unknown``
      - fact
      - ``convert("ENSG00000161570", from_release=75)``
      - Ensembl's step at 75→76 joins genes that never lie on one assembly at one time, and nothing tells them apart
        (a sequence of one name, or a scaffold); Ensembl's mapping of GRCh37 onto GRCh38 carries none of the earlier
        gene's bases; the path follows Ensembl's record.
    * - ``shared_identifier``
      - warning
      - ``convert("ENSG00000002079", from_release=113)``
      - The best answer is reached through the shared identifier MYH16: where Ensembl's record gives the gene no
        successor and no other kind of statement speaks, the path passes to another gene that carried the same
        identifier, where their places overlap or cannot be compared; that is IDTrack's inference, not Ensembl's
        record.
    * - ``shared_identifier_beside``
      - warning
      - ``convert("ENSG00000099389", from_release=61)``
      - ENSG00000099389.3 (releases 50–61) and ENSG00000240108.1 (releases 56–107) both exist at 56–61: the link
        through a shared identifier joins two genes that lived side by side, so the gene it enters is a plausible
        successor at that place, not one Ensembl's record proves.
    * - ``places_unknown``
      - warning
      - ``convert("ENSG00000196622", from_release=72)``
      - 1 link through a shared identifier on the best answer's path joins genes that never lie on one assembly at one
        time, and nothing tells them apart (a sequence of one name, or a scaffold): taken without comparing places;
        Ensembl's mapping of GRCh37 onto GRCh38 carries none of the earlier gene's bases.

No note states or compares the releases between two genes that carried one identifier: that distance is evidence of
nothing.

How the answer was decided
~~~~~~~~~~~~~~~~~~~~~~~~~~

These notes read the kinds of statement that decided an answer (``result.decided_by``, ``result.record_answer``,
``result.agreement`` with its origins, and the rows of ``result.evidence``: :doc:`glossary`). Each sentence is given
with its values in angle brackets.

.. list-table::
    :header-rows: 1
    :widths: 22 8 25 45

    * - Code
      - Tone
      - When
      - Its sentence
    * - ``contested``
      - warning
      - a kind of statement below the one that decided names only other genes
      - <kind> names <genes>, while the answer is decided by <kind>: the answer stands, and the independent origins for
        and against it are <n>:<m> (<origins> against <origins>).
    * - ``id_kept_content_moved``
      - warning
      - the id read is still listed, and one other gene holds strictly more of its transcripts of the release read (a
        release given)
      - <id> is still listed at <r>, but <gene> holds <k> of its <n> transcripts of release <r>: it answers a tie of the
        id and that gene, each with its evidence, while Ensembl's record names the id.
        Across a change of assembly: ... the answer stays Ensembl's record's gene, and the gene that holds the
        transcripts is a candidate.
    * - ``record_contradicted``
      - warning
      - the record names one gene, the transcripts (alone within one assembly, or with a second origin) another
      - Ensembl's gene record names <gene>, and <kind> name <gene>: the answer is that gene, and the record's own
        answer is shown beside it (record_answer).
    * - ``mitochondrial_genome``
      - warning
      - the record names a gene only across the mitochondrial genome and a nuclear sequence
      - Ensembl's gene record names <gene> only across the mitochondrial genome and a nuclear sequence (Ensembl gave
        the id of a gene of one to a gene of the other): it counts for nothing and stays in the record's own answer
        (record_answer); the answer is <gene> (or: no other statement gives an answer).
    * - ``fork_separated``
      - fact
      - the first kind to speak names several genes, a kind below names one of them (only where a constant of
        :py:mod:`idtrack.engine.defaults` lets a kind separate; none does in this version)
      - <kind> names <n> genes (<genes>); <kind> names <gene> alone of them, which is the answer.
    * - ``transcript_record``
      - warning
      - a gene read's record names no gene, and its transcripts name genes of the answer (one note per gene read)
      - Ensembl's gene record of <gene> is silent; at <r> <gene> holds <k> of its <n> transcripts of release <r>
        (<transcripts>).
    * - ``same_coordinates``
      - warning
      - record and content are silent; the gene at the identical place is the answer
      - Ensembl's record of <gene> and of its transcripts ends; <gene> lies at exactly the same place (IDTrack's
        inference).
    * - ``record_key``
      - warning
      - record, content and place are silent and the keys are a kind (:py:data:`idtrack.engine.defaults.KEYS_ARE_A_KIND`,
        off by default); the answer holds the other databases' records that were the gene's own
      - Ensembl's record of the gene read and of its transcripts ends and no gene lies at its place; <gene> holds as
        its own the records that were the gene's own (<keys>) (IDTrack's inference).
    * - ``gene_at_old_place``
      - warning
      - the record names one gene, which is the answer, while another gene lies at the identical place of the gene
        read: listed, not best; the answer is contested
      - Ensembl's gene record names <gene>, which is the answer, while <gene> lies at the identical place of <gene>
        (; <gene> also holds the records of other databases that were its own): it is listed as another candidate.

The records of the identifier's own database
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These notes read the two readings of a name or of another database's identifier (``result.reading_agreement``,
``result.written_by``, an other reading of reason ``other_writer``, ``Candidate.sources``) or are made by the reading of
an identifier by its own database's records (:py:mod:`idtrack.notes`: :py:func:`~idtrack.notes.meanings_note`,
:py:func:`~idtrack.notes.alias_only_note` and the others). This version reads no such record, so no conversion gives
them.

.. list-table::
    :header-rows: 1
    :widths: 22 8 25 45

    * - Code
      - Tone
      - When
      - Its sentence
    * - ``writers_disagree``
      - warning
      - the two readings lead to different genes
      - <id> read as Ensembl's annotation wrote it and read by its own database's record lead to different genes; the
        answer follows <writer> (<genes>), and the other reading gives <genes>.
    * - ``authority_agrees``
      - fact
      - the two readings give the same gene
      - The record of <id>'s own database (<source>) gives the same gene as Ensembl's reading: <gene>.
    * - ``authority_only``
      - fact
      - the identifier's own database pairs it with the gene; Ensembl attaches it to no gene at the release read
      - <source> pairs <id> with <gene>; Ensembl attaches <id> to no gene at release <r>.
    * - ``authority_undated``
      - warning
      - several undated records of one database claim the string
      - <n> records of its own database claim <id> and nothing dates them (<key> gives <genes>; ...): the reading is a
        tie of the records.
    * - ``replaced_by_database``
      - fact
      - the identifier's own database replaced it
      - <database> replaced <id> by <id> (<date>), which was followed.
    * - ``withdrawn_by_database``
      - warning
      - the identifier's own database withdrew it and names no successor
      - <database> <withdrew> <id> and names no successor; <genes>, which Ensembl once attached it to, is another
        reading, not the answer.
    * - ``last_attached``
      - warning
      - the answer rests on an identifier the target release no longer attaches
      - The answer rests on <id>, which the target release no longer attaches to a gene; release <r> (<date>) was the
        last that did.
    * - ``several_meanings``
      - warning
      - the name denotes several entities over the releases it was read at
      - <name> has <n> meanings over the releases it was read at (<r>–<r>: <genes>; ...): each is returned with its
        releases, and none is chosen.
    * - ``alias_only``
      - warning
      - no database ever issued the string as an identifier of its own
      - No database ever issued <string> as an identifier of its own; <database> records it only as an alias, so
        <genes> are candidates, never a silent answer.
    * - ``content_elsewhere``
      - warning
      - the gene the identifier's own database gives has lost its transcripts and records to another gene
      - The record of <id>'s own database gives <gene>, which holds at <r> neither the transcripts nor the records of
        other databases it had: <gene> holds them.

The ids in the database asked
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. list-table::
    :header-rows: 1
    :widths: 22 8 25 45

    * - Code
      - Tone
      - Example
      - Its sentence
    * - ``final_other_release``
      - warning
      - a target attached, at the target release, to a transcript or translation the gene had at another release
      - <ids> is attached at <r> to a transcript or translation that <gene> had at another release, not to the gene
        itself.
    * - ``one_gene``
      - fact
      - ``convert("ENSG00000141510", to_database="RefSeq_mRNA")``
      - The 25 targets are every id ENSG00000141510.20 carries in RefSeq_mRNA at 115: IDTrack converts the gene, not
        the counterpart of ENSG00000141510 alone.
    * - ``projected_symbols``
      - fact
      - pig ``convert("TP53", to_database="HGNC Symbol")``
      - HGNC Symbol is not the organism's name authority at 115 (VGNC Symbol): it holds another authority's symbols as
        Ensembl projects them onto this organism's genes.
    * - ``cross_reference``
      - fact
      - ``convert("NM_000546.5")``
      - NM_000546.5 was read as an id of RefSeq_mRNA: RefSeq_mRNA reaches the graph as Ensembl's cross-references, so
        the answer is the gene Ensembl attaches, which the database's own file can give otherwise.
    * - ``target_at_other_releases``
      - fact
      - ``convert("ENSG00000228463", to_database="HGNC Symbol")``
      - No gene of the answer has an id in HGNC Symbol at 115; HGNC Symbol gives ENSG00000228463.11 an id at release
        55.

A code without an example above is rare in the graphs of Ensembl 115: in the answers to three public feature files of
10x Genomics (pbmc3k of 2016, pbmc1k and pbmc500 of 2019), their gene ids and their symbols each read with and without
the release of the file and converted to Ensembl genes and to HGNC symbols (823,016 answers), none of
``never_active``, ``no_gene_at_start``, ``also_read_same_step`` or ``final_other_release`` occurs; its
sentence is given with its values in angle brackets.

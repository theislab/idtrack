.. _notes:

===================
What an Answer Says
===================

Every result of a conversion says what became of the identifier, in one word (``result.change``), and what a reader
should weigh, in sentences (``result.notes``). Both are made from the result's own fields (how the string was read,
the candidates, the path of each) and from the graph's look-ups of names (which genes a database gives a name at a
release, which ids a gene carries in a database): a sentence says nothing that these do not show. The rules are those
of :py:mod:`idtrack.notes`; the words are defined in the :doc:`glossary`.

.. literalinclude:: examples/notes/01_naa38.py
    :language: python

.. literalinclude:: examples/notes/01_naa38.out
    :language: text

Here ``api`` is the human graph of Ensembl 116 and ``pig`` the pig's, as in every example of this page; the sentences
of the tables below are those the examples return, written by running them.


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
      - Example (human, to 116)
    * - ``reassigned``
      - The organism's name authority gives the string, at the target release, to a gene outside the best answer and
        to no gene of it (note ``name_now_another_gene``).
      - ``NAA38`` from 75: LSM8; HGNC gives NAA38 to ENSG00000183011 at 116.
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
      - ``GNB2L1`` from 75: ENSG00000204628, named RACK1 at 116.
    * - ``unchanged``
      - None of the above.
      - ``TP53``.
    * - ``retired``
      - No candidate: a gene was read and no link leads from it to a gene at the target release (note
        ``no_path_to_target``).
      - ``ENSG00000237683``, read at 75.

A result without a candidate and without a gene read (not found, an unknown version, an error, an identifier attached
to no gene) has no change (``None``). The candidates are the genes with an id in the database asked; with a database,
the genes of the answer without one are listed apart (``no_target_genes``) and stay genes of the answer, so that
``split`` counts them as it does without a database.

.. literalinclude:: examples/notes/02_changes.py
    :language: python

.. literalinclude:: examples/notes/02_changes.out
    :language: text

Every word but ``unchanged`` and ``retired`` has its note, and a row can hold several of these classes at once
(``HIST1H4A`` from 75 is split, merged and replaced): ``change`` names the first, the notes name each.


.. _notes-notes:

What a reader should weigh: the notes
-------------------------------------

A note (:py:class:`idtrack.results.Note`) has a ``code`` of :py:data:`idtrack.results.NOTE_CODES`, its ``tone``
(``warning``: it changes how far the answer can be trusted; ``fact``: it says what happened), a ``text`` that names the
row's own identifiers, genes and releases, and the ``genes`` and ``releases`` it is about. Each code also has a short
``title`` in the vocabulary (``NOTE_CODES[code].title``: a few words that name the note where its sentence does not
fit, a column or a label), which the note itself does not carry; the tables below show it beside the code. A result
lists first the notes of its status (:py:data:`idtrack.results.STATUS_NOTE_CODES`, in that order: why there is no target, that the
identifier was read at another release than the one given, that a version was not judged), then its warnings, then
its facts. The command line prints the codes (``notes``); a table's ``note`` column holds the first warning's sentence
(or the first fact's).

Every note reads the best answer and the steps of its path. A conversion builds the path of every candidate for its
notes whether or not ``explain`` was asked, and leaves it out of the result where it was not: the answer is the same
either way (:ref:`known-costs` gives what building it costs).

The sentences below are those the examples return, cut after 300 characters.

Why there is no target, or another question was answered
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. include:: examples/notes/03_status.out

How the string was read
~~~~~~~~~~~~~~~~~~~~~~~

.. include:: examples/notes/04_reading.out

Other readings of the string
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each is a reading of ``result.other_readings`` (:ref:`reading-rules`, :ref:`reading-offered`), said in words. None
changes the answer.

.. include:: examples/notes/05_readings.out

What the answer is made of, and what became of the gene
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. include:: examples/notes/06_answer.out

The links of the path
~~~~~~~~~~~~~~~~~~~~~

.. include:: examples/notes/07_path.out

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
      - the id read is still listed, and one other gene holds strictly more of its transcripts of the release read,
        counted by the transcripts that vote (a release given; :ref:`concept-ranking`, rule D)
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
    * - ``gene_at_old_place``
      - warning
      - the record names one gene, which is the answer, while another gene lies at the identical place of the gene
        read: listed, not best; the answer is contested
      - Ensembl's gene record names <gene>, which is the answer, while <gene> lies at the identical place of <gene>
        (; <gene> also holds the records of other databases that were its own): it is listed as another candidate.

The ids in the database asked
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. include:: examples/notes/08_database.out

A code without an example call above is given with its values in angle brackets.

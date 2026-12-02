.. _glossary:

========
Glossary
========

IDTrack uses one word for one thing, in every output: the results of :py:meth:`idtrack.API.convert` and
:py:meth:`idtrack.API.convert_many`, the command line, the harmonizer and the web app. This page defines each word once.
The words that a row of an output carries (its status, route, change, notes and the classes of a report) are tables
of :py:mod:`idtrack.results`, each word with its meaning, so that a program reads the same words a person does:

.. code-block:: python

    from idtrack.results import CHANGES, NOTE_CODES, ROUTES, STATUSES

    for status, meaning in STATUSES.items():
        print(f"{status:<16} {meaning}")
    print(list(ROUTES), list(CHANGES))
    print(NOTE_CODES["read_at_another_release"].tone)

.. code-block:: text

    converted        One gene at the target release, and its id in the database asked.
    tie              Several genes (or several ids of one gene) that the evidence cannot rank, returned together, never chosen among.
    no_target        A gene was reached, but it has no id in the database asked at the target release; the candidates hold the genes.
    unresolved       The identifier is in the graph, but neither a recorded nor an inferred link leads from it to a gene at the target release.
    not_found        The string is no identifier of the graph at any release.
    unknown_version  An Ensembl id or a sequence accession with a version the graph does not hold.
    error            In a batch, the conversion of this item raised an error (a missing value, an exceeded budget).
    ['same_id', 'gene_record', 'transcript_record', 'inferred'] ['unchanged', 'renamed', 'reassigned', 'replaced', 'split', 'merged', 'retired']
    warning


The things
----------

.. glossary::

    identifier
        Any string that stands for a gene in a list: an Ensembl gene id, a symbol, an id of another database.

    gene id
        An Ensembl stable gene identifier (``ENSG00000141510``), with or without its version (``ENSG00000141510.20``).

    symbol
        A gene's short name as a nomenclature committee approves it or a database writes it (``TP53``).

    gene list
        The identifiers of a dataset, a gene set, a resource or a model, in whatever form
        (:py:class:`idtrack.results.GeneList`). A model's fixed gene list is its **vocabulary**.

    database
        A source of identifiers that Ensembl attaches to its genes: the nomenclature committees (HGNC, MGI, VGNC),
        NCBI Gene, RefSeq, UniProt and the others a graph holds (:doc:`databases`). An identifier is *of* a database;
        ``from_database`` names the database an identifier is read as, ``to_database`` the database of the answer.

    release
        One numbered release of Ensembl's gene annotation (release 98, September 2019; :doc:`releases`). An
        identifier is read at a release (``from_release``) and converted to a release (``to_release``).

    range of releases
        Releases from a first to a last, inclusive, that a list cannot tell apart (:py:class:`idtrack.releases.ReleaseRange`,
        written ``74-75``). A result's ``read_at`` is the range it was read at: one release, or several.

    assembly
        The genome sequence a release is made on (GRCh37, GRCh38).

    graph
        One organism's identifiers of every database and their links over all its releases, as one file
        (:doc:`concepts`).

    provenance
        What an output was made with: the version of IDTrack, the graph's content digest, the records the graph holds
        with their dates (Ensembl's releases and the files of the databases' own records: :ref:`graphs-sources`), the
        options that change an answer and the time (:py:class:`idtrack.results.Provenance`). A batch carries it
        (``table.provenance``).


What came back: the status
--------------------------

.. glossary::

    status
        What came back for one identifier, one word of :py:data:`idtrack.results.STATUSES`: ``converted``, ``tie``,
        ``no_target``, ``unresolved``, ``not_found``, ``unknown_version`` or ``error``
        (:ref:`concept-statuses` says what to do with each).

    tie
        Several genes that the evidence cannot rank (or several ids of one gene in the database asked): returned
        together, never chosen among (:ref:`concept-ties`).

    unresolved
        An identifier for which neither a recorded nor an inferred link leads to a gene at the release asked.

    no target
        A gene was reached, but it has no id in the database asked (status ``no_target``).


What the answer rests on: the route
-----------------------------------

.. glossary::

    route
        What an answer rests on, one word of :py:data:`idtrack.results.ROUTES`, from the strongest to the weakest: the
        identifier is the answer's own gene id or a name of it (``same_id``); Ensembl's gene id history leads to the
        answer (``gene_record``); the answer holds the transcripts of the gene read, by Ensembl's record of them
        (``transcript_record``); the identifier was carried by the record of its own database
        (``authority_record``); the answer is IDTrack's inference (``inferred``). The strongest kind of evidence that
        names the gene decides (:py:func:`idtrack.results.route_of`).

    recorded link
        A step from one gene id to its successor that Ensembl's history states, with Ensembl's mapping score.

    inferred link
        A link IDTrack makes where Ensembl records no successor: to the gene at the identical place, to the gene that
        holds the records of other databases that were the gene's own, or, last, to a gene at the same place that
        carried the same identifier (a link through a **shared identifier**, the kind ``shared_identifier``, which
        :ref:`concept-bridges` describes under the name of a bridge); ``inference=False`` follows Ensembl's record
        alone.

    path
        The links from the identifier as written to the answer, as IDTrack returns it with ``explain=True``
        (:ref:`concept-explained-path`; its steps' kinds are :py:data:`idtrack.results.STEP_KINDS`). Both sides of a
        link through a shared identifier are steps of the kind ``shared_identifier``, and the links of that kind that
        the search considered are listed with the rule that took or refused each
        (:py:class:`idtrack.results.SharedIdentifierCheck`, :py:data:`idtrack.results.SHARED_IDENTIFIER_RULES`).


What decided the answer: statements, origins, evidence
------------------------------------------------------

.. glossary::

    statement
        One kind of evidence about which gene of the target release a gene is, one word of
        :py:data:`idtrack.results.STATEMENTS`, read in this order: the ``record`` (Ensembl's gene id history, and the
        id itself where it is still listed), the ``content`` (the genes that hold the gene's transcripts), the
        ``place`` (the gene at the identical place), the ``keys`` (the genes that hold, as their own, the records of
        other databases that were the gene's own) and, last, a ``shared_identifier``.

    decided by
        The kind of statement that produced an answer (``decided_by``, one word of
        :py:data:`idtrack.results.DECIDED_BY`): a statement, ``same_release`` for an identifier asked for the release it
        was read at, or ``tie``. Empty where a conversion does not state it.

    record answer
        What Ensembl's gene record alone gives (``record_answer``), stated beside every answer so that an answer that
        departs from the record never does so silently.

    origin
        An independent source of evidence (:py:data:`idtrack.results.ORIGINS`): Ensembl's ``mapping`` of stable ids
        (the record and the content are one origin), the ``coordinates`` of the genes, and the ``attachment`` of
        another database's record.

    agreement
        How many origins agree on an answer, one word of :py:data:`idtrack.results.AGREEMENTS`: ``corroborated`` (two
        or three name it and none names only other genes), ``single`` (one names it) or ``contested`` (an origin names
        only other genes; ``origins_for`` and ``origins_against`` say which).

    evidence row
        One row of an answer's evidence (:py:class:`idtrack.results.EvidenceRow`): a kind of
        :py:data:`idtrack.results.EVIDENCE_KINDS`, the gene read, the gene it names, the objects that say so
        (transcripts, records of other databases, identifiers) and the events of Ensembl's history that carried them,
        each with its score and its fork, so that a program can find the same facts in the graph.

    fork
        The events of one identifier at one step between two releases that name more than one successor (a split; read
        towards an earlier release, a merge). A score of Ensembl's is compared only inside one fork.

    class of an answer
        A label of four parts (:py:func:`idtrack.results.class_of`): what decided the answer, the agreement, how the
        assemblies of the two releases relate (:py:data:`idtrack.results.ASSEMBLY_RELATIONS`) and whether a fork lies
        on the way, as in ``content/contested/same/no_fork``. It is a label, never a number.

    writer
        Who wrote an identifier (:py:data:`idtrack.results.WRITERS`): an ``annotation`` (the features of a count
        table), or the identifier's own database (``authority``: a symbol as its naming committee records it).


What became of the identifier: the change
-----------------------------------------

.. glossary::

    change
        What became of an identifier between the release it was read at and the target release, one word of
        :py:data:`idtrack.results.CHANGES`: ``unchanged``, ``renamed``, ``reassigned``, ``replaced``, ``split``,
        ``merged`` or ``retired``.

    retired
        A gene id that Ensembl no longer lists.

    replaced
        A retired gene id for which Ensembl records a successor; **split** and **merged** where one becomes several or
        several become one.

    renamed
        A gene whose symbol changed while the gene stayed.

    reassigned
        A symbol taken from one gene and given to another.

    identifier history
        What became of an identifier from release to release: the part Ensembl records and what IDTrack infers where
        the record ends.


What a reader should weigh: the notes
-------------------------------------

.. glossary::

    note
        One thing a reader should weigh about an answer, in words (:py:class:`idtrack.results.Note`): a code of
        :py:data:`idtrack.results.NOTE_CODES`, its tone and a sentence. A result's ``notes`` hold the notes of its
        status first (why it has no target, that it was read at another release than the one given).

    tone
        How much a note weighs (:py:data:`idtrack.results.NOTE_TONES`): a ``warning`` changes how far the answer can be
        trusted; a ``fact`` says what happened.


What happens to a join
----------------------

.. glossary::

    exact matching
        Joining two gene lists by equal strings: by gene id, or by symbol.

    through identifier history
        Joining with each identifier read at the release of its list and carried along its history to one release.

    report class
        The class of a feature in a report of a join, a crosswalk or a vocabulary
        (:py:data:`idtrack.results.REPORT_CLASSES`): for a join ``kept``, ``lost_by_id``, ``lost_by_symbol``,
        ``restored``, ``another_gene_by_symbol``, ``merged``, ``tie``, ``unresolved``, ``not_found`` and ``error``
        (:doc:`joining`); for a crosswalk and a vocabulary map, :doc:`crosswalks` and :doc:`vocabularies`.

    lost
        A gene of one list with no row in the join.

    restored
        A gene that exact matching lost and the join through identifier history puts right.

    to date a list
        To infer the release of a list from its identifiers (:py:class:`idtrack.results.ListDate`): the answer is a
        range of releases the identifiers cannot tell apart.

.. _glossary:

========
Glossary
========

IDTrack uses one word for one thing, in every output: the results of :py:meth:`idtrack.API.convert` and
:py:meth:`idtrack.API.convert_many`, the command line, the harmonizer and the web app. This page defines each word once.
The words that a row of an output carries (its status, route, change, notes and the classes of a report) are tables
of :py:mod:`idtrack.results`, each word with its meaning, so that a program reads the same words a person does:

.. literalinclude:: examples/glossary/01_tables.py
    :language: python

.. literalinclude:: examples/glossary/01_tables.out
    :language: text


The things
----------

.. glossary::

    identifier
        Any string that stands for a gene in a list: an Ensembl gene id, a symbol, an id of another database.

    gene id
        An Ensembl stable gene identifier (``ENSG00000141510``), with or without its version (``ENSG00000141510.21``).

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

    repository
        The folder of graph files a graph is named in (``idtrack_cache``, or ``-r``, or ``IDTRACK_REPOSITORY``):
        :doc:`graphs`. A build also keeps Ensembl's downloaded tables there.

    provenance
        What an output was made with: the version of IDTrack, the graph's content digest, the options that change an
        answer and the time (:py:class:`idtrack.results.Provenance`). A batch carries it (``table.provenance``).


How a string is read
--------------------

.. glossary::

    meaning
        What a string stood for over the releases: one record of the database that issued it (a symbol of a naming
        committee, an accession, an Ensembl id), with the releases at which the graph holds it
        (:py:meth:`idtrack.TheGraph.meanings`). An identifier has one meaning; a name reused for another gene has
        several.

    two questions
        A call without a release asks *what does this label denote?*: the string is read by its meanings where the
        graph holds it, and its other meanings are listed beside the answer. A call with a release, a range or
        ``"infer"`` asks *what became of what that release called so?*: the identifier is read as that release
        wrote it (:ref:`reading-two-questions`).

    other reading
        Another way the same string can be read, reported beside the answer and never taken for it
        (:py:class:`idtrack.results.OtherReading`, ``result.other_readings``, with its reason of
        :py:data:`idtrack.results.READING_REASONS`): its meanings at other releases, a name that is also another
        gene's synonym, the symbols a spreadsheet turned into a date, a Greek letter written as its Latin initial.
        Only the readings of the same step of matching (``same_step``) join the answer.

    match
        How the string matched the identifier it was read as (``result.match``): a step of
        :py:data:`idtrack.results.MATCH_STEPS` after the prefixes of :py:data:`idtrack.results.MATCH_PREFIXES` that
        apply, ``"punctuation:synonym:exact"`` (:ref:`reading-match`).

    read at
        The release, or the range of releases, a string was read at (``result.read_at``); ``read_at_given`` is what
        the call gave.

    final database
        The database of an answer's targets: the one a call names with ``to_database`` (``ensembl_gene`` without
        it). A result holds it as ``final_database``; :py:meth:`idtrack.API.final_databases` lists those of a
        release.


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
        An identifier for which neither a recorded link, the successor by transcripts nor an inferred link leads to a
        gene at the release asked. What Ensembl's records say of such a gene id over all its releases is its page,
        :py:meth:`idtrack.API.gene_page` (:doc:`genes`).

    no target
        A gene was reached, but it has no id in the database asked (status ``no_target``).


What the answer rests on: the route
-----------------------------------

.. glossary::

    route
        What an answer rests on, one word of :py:data:`idtrack.results.ROUTES`, from the strongest to the weakest: the
        identifier is the answer's own gene id or a name of it (``same_id``); Ensembl's gene id history leads to the
        answer (``gene_record``); the answer holds the transcripts of the gene read, by Ensembl's record of them
        (``transcript_record``); the answer is IDTrack's inference (``inferred``). The strongest kind of evidence that
        names the gene decides (:py:func:`idtrack.results.route_of`).

    recorded link
        A step from one gene id to its successor that Ensembl's history states, with Ensembl's mapping score.

    successor by transcripts
        The gene of the target release that holds the most of a gene's transcripts, carried by Ensembl's own events of
        transcripts and translations (the kind of statement ``content``, the route ``transcript_record``). Ensembl names
        no gene from those events: the successor by transcripts is IDTrack's derivation from them, and it answers with
        ``inference=False`` too.

    inferred link
        A link IDTrack makes where Ensembl records no successor: to the gene at the identical place (the evidence kind
        ``same_coordinates``, the place class ``identical``), or, last, to a gene whose place overlaps or cannot be
        compared and that carried the same identifier (a link through a **shared identifier**, the kind
        ``shared_identifier``); ``inference=False`` follows Ensembl's record and the successor by transcripts alone.
        Publications on IDTrack and its benchmark repository name the three groups of links so: **Ensembl's gene
        history** (recorded links), the **successor by transcripts** (derived from Ensembl's recorded events) and the
        **inferred** links (the identical place, a shared identifier).

    bridge
        A link through a shared identifier (above). The word stays in the names of a setting and a table:
        :py:attr:`idtrack.settings.SearchSettings.bridge_limit`, :py:data:`idtrack.settings.NON_BRIDGING_DATABASES`.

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
        ``place`` (the gene at the identical place) and, last, a ``shared_identifier``: four kinds (Ensembl's gene
        history, the successor by transcripts, the identical place and a shared identifier). The first
        that names a gene gives the answer; where it names several, the answer is a tie of them. The table also lists
        the ``keys`` (the records of other databases the gene held), which are no kind of statement: rows that name no
        gene, decide nothing and count in no agreement.

    decided by
        The kind of statement that produced an answer (``decided_by``, one word of
        :py:data:`idtrack.results.DECIDED_BY`): a statement, ``same_release`` for an identifier asked for the release it
        was read at, or ``tie``. Empty where a conversion does not state it.

    record
        **Ensembl's record** of a gene: the events of its gene id history, and the gene id listed at a release. The kind
        of statement ``record``, the route ``gene_record`` and ``record_answer`` are of it. Ensembl's events of
        transcripts and translations are recorded too, but name no gene: the successor by transcripts is derived from
        them (above). A record of another database is a key; everything else Ensembl publishes is its tables.

    key
        A record of another database that a gene holds (a naming committee's record, an NCBI gene, a protein or
        transcript entry), apart from Ensembl's gene record. The keys a gene read held travel with an answer as rows of
        the kind ``record_key`` and decide nothing.

    record answer
        What Ensembl's gene record alone gives (``record_answer``), stated beside every answer so that an answer that
        departs from the record never does so silently.

    origin
        An independent source of evidence (:py:data:`idtrack.results.ORIGINS`): Ensembl's ``mapping`` of stable ids
        (the record and the content are one origin), the ``coordinates`` of the genes, and the ``attachment`` of
        another database's record behind a shared identifier. The text of ``ORIGINS`` names the keys under the
        attachment too, but the keys count in no agreement.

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
        the record ends. The whole recorded life of one gene id is :py:meth:`idtrack.API.gene_page` (:doc:`genes`).


What a reader should weigh: the notes
-------------------------------------

.. glossary::

    note
        One thing a reader should weigh about an answer, in words (:py:class:`idtrack.results.Note`): a code of
        :py:data:`idtrack.results.NOTE_CODES`, its tone and a sentence. The vocabulary gives each code a short title
        too (``NOTE_CODES[code].title``), read by the code where the sentence does not fit. A result's ``notes`` hold
        the notes of its status first (why it has no target, that it was read at another release than the one given).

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
        ``restored``, ``another_gene_by_symbol``, ``merged_in_list``, ``tie``, ``unresolved``, ``not_found`` and ``error``
        (:doc:`joining`); for a crosswalk and a vocabulary map, :doc:`crosswalks` and :doc:`vocabularies`.

    lost
        A gene of one list with no row in the join.

    restored
        A gene that exact matching lost and the join through identifier history puts right.

    to date a list
        To infer the release of a list from its identifiers (:py:class:`idtrack.results.ListDate`): the answer is a
        range of releases the identifiers cannot tell apart.

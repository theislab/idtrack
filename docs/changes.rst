Changes
=======

What changed for users, newest first. For each version, after the day it was released: what you must do, the answers
that change, and what is new.
Version numbers follow ``pyproject.toml``; the package, its web app (`idtrack-web
<https://github.com/theislab/idtrack-web>`_) and its benchmark repository (`idtrack-reproducibility
<https://github.com/theislab/idtrack-reproducibility>`_) carry one version number, and each release tags all three
``v<version>``.


0.2.0 (2026-12-17)
------------------

**What you must do:** rename what your code calls, as the table says; nothing is kept under its old name. Fetch or
build your graphs again: a graph file of 0.1.3 (graph format 7 replaces 6) is not read, and a graph of 0.2.0 has
another content digest than the 0.1.3 graph of the same organism and release.

**The released graphs end at Ensembl 116** (June 2026), where those of 0.1.3 ended at 115. At 116 Ensembl gives human
and mouse genes many more transcripts and translations and new versions of many of their genes, and links HGNC symbols
to far fewer rabbit genes (:doc:`organisms` gives the counts); an answer to 115 is asked with ``to_release=115``.

.. list-table::
    :header-rows: 1
    :widths: 45 55

    * - 0.1.3
      - 0.2.0
    * - ``convert(..., final_database=...)``, ``convert_many(..., final_database=...)``,
        ``gene_to_database(gene, final_database, ...)``, ``HarmonizeFeatures(final_database=...)``
      - ``to_database=`` (beside ``to_release``); the harmonizer's ``default_final_database`` is
        ``default_to_database``
    * - ``convert(..., allow_bridges=False)``
      - ``inference=False`` (IDTrack's inferred links, the bridges, turned off)
    * - status ``no_conversion``
      - ``unresolved``; the harmonizer's ``unconverted_no_conversion`` is ``unconverted_unresolved``, and its
        report's ``no_conversion`` is ``unresolved``
    * - ``result.reason``, ``result.reasons``, ``idtrack.results.REASONS``, ``API.reason_text``
      - ``result.notes`` (:py:class:`idtrack.results.Note`: the same codes, with a tone and a sentence),
        ``result.note_codes()``, :py:data:`idtrack.results.NOTE_CODES`
    * - ``result.from_release``, ``from_release_given``, ``from_release_fallback``
      - ``result.read_at``, ``read_at_given`` (each a :py:class:`idtrack.releases.ReleaseRange`; ``.release`` is
        its one release), ``read_at_fallback``
    * - ``result.from_release_inferred``
      - removed: the release was chosen by the rule without a release where ``read_at_given is None`` or
        ``read_at_fallback``
    * - ``convert_many`` returns a list
      - a :py:class:`idtrack.results.ConversionTable`: a sequence of the results with their provenance
    * - ``API.classify``, ``API.classification_summary``, ``idtrack.api.BINS``
      - removed; ``table.summary()`` counts the results by status, route, change and note
    * - ``idtrack convert --final-database``, ``--no-bridges``; its column ``reason``
      - ``--to-database``, ``--no-inference``; the column ``notes`` (the codes of the notes)
    * - ``idtrack verify --repository``
      - ``idtrack verify --tables``; ``--repository`` (``-r``) of every command is now the folder of graph files
        (:doc:`graphs`)
    * - ``idtrack convert <graph file>``, ``info <graph file>``, ``verify <graph file>``
      - a graph's name: a file, an organism (``human``), ``<organism>@<release>`` or the start of its content digest,
        resolved in the repository (:doc:`graphs`)
    * - ``idtrack convert --json``; its output of four columns
      - ``--format json`` (or ``tsv``, the default, or ``xlsx``), ``-o``; a table of the standard columns with its
        provenance (:ref:`cli-outputs`)
    * - a search stopped after 30 seconds (``SearchSettings.budget_seconds``) or 200,000 search states
      - no limit of time unless you give one (``budget_seconds=None`` by default), and a budget of 10,000,000 search
        states that counts the whole work of a search (:ref:`limitation-budget`)
    * - ``Candidate.bridges``, ``Candidate.bridge_gap``
      - removed; with ``explain=True`` a bridge is two steps of the kind ``shared_identifier`` on the candidate's
        path, and no release distance between its two sides is stated
    * - ``PathStep.splits`` and ``merges`` counted from the edges of the explained path
      - the event's stored fork and merge groups, also where Ensembl maps an id to itself at the same step (a step's
        ``reason`` follows them: ``merge`` where a ``replaced`` was counted)
    * - step kinds ``bridge_near``, ``bridge_far``
      - ``shared_identifier`` for both; ``PathStep.reason`` is ``shared_identifier_out`` or ``shared_identifier_in``
    * - ``result.path.bridges``, ``idtrack.results.BridgeCheck``, ``BRIDGE_RULES``, ``BRIDGE_RULES_TAKEN``
      - ``result.path.shared_identifiers``, :py:class:`idtrack.results.SharedIdentifierCheck`,
        :py:data:`idtrack.results.SHARED_IDENTIFIER_RULES`, ``SHARED_IDENTIFIER_RULES_TAKEN``
    * - the rule and the relation of places ``same_place`` (``BridgeCheck.through``, ``PathStep.places``,
        :py:data:`idtrack.results.PLACE_RELATIONS`)
      - ``places_overlap``: the two places share a base, beside ``places_apart``
    * - ``result.decided_by`` as a criterion of the ranking; ``idtrack.results.CRITERIA``
      - ``result.decided_by`` is the kind of statement that produced the answer
        (:py:data:`idtrack.results.DECIDED_BY`); ``CRITERIA`` is removed
    * - ``API.source_inference(ids, mode="release")``, ``API.infer_source(...)``; ``idtrack.api.SOURCE_SIGNIFICANCE``
      - ``API.date_list(ids)`` (:py:class:`idtrack.results.ListDate`; the band of each kind of identifier is in its
        ``by_kind``); ``idtrack.dating.SIGNIFICANCE``. The modes ``complete``, ``assembly`` and
        ``assembly_release`` of a list are gone: a list is dated by release, on the assembly that serves it.
    * - ``idtrack.engine.Track.identify_source(ids, mode)``; ``idtrack.engine.SOURCE_MODES``
      - removed: ``API.date_list(ids)`` dates a list (above); the counts of each release are in its ``by_kind``
    * - ``idtrack.releases.provenance()["disagreements"]``: ``{release, ens_release, archive_list, taken}``
      - ``{release, about, ens_release, archive_list, taken}``, ``about`` ``month`` or ``archive``
    * - ``Candidate.score``, ``unscored_steps``, ``annotation``, ``entry_support``, ``own_version``,
        ``same_as_query``, ``external_steps``, ``history_steps``; ``idtrack.engine.ranking``
      - removed: the rules of :ref:`concept-ranking` decide; Ensembl's scores are in the rows of evidence
        (``result.evidence``), each with its fork
    * - the notes ``split_ranked``, ``own_continuation``, ``unscored``
      - removed with the ranking they described; ``contested``, ``id_kept_content_moved`` and
        ``record_contradicted`` say what decided
    * - the harmonizer's status ``unconverted_ambiguous``, its report's ``ambiguous``
      - ``unconverted_tie``, ``tie`` (:ref:`harmonization-ties`)
    * - the merged object's ``var["intersection"]``
      - ``varm["idtrack_measured"]``, the features by datasets that measured them
        (``adata.varm["idtrack_measured"].all(axis=1)`` is the old column)
    * - ``HarmonizeFeatures(from_release_by_dataset=None)``, a dict of releases; ``harmonizer.matchings[name]`` a list
      - ``from_release_by_dataset="infer"`` (the default), one reading for every dataset or ``{name: reading}``, a
        reading being a release, a range, ``"infer"`` or a year of writing; ``harmonizer.matchings[name]`` a
        :py:class:`idtrack.results.ConversionTable`, and :py:func:`idtrack.harmonize.convert_features` returns one

**Answers that change:** an answer is decided by kinds of statement read at the target release
(:ref:`concept-ranking`). A gene retired without a recorded successor answers the gene that holds its transcripts at
the target release, where 0.1.3 answered nothing or a gene reached through an identifier two genes carried; a split
answers a tie of the branches the record names, where 0.1.3 chose one by the product of Ensembl's scores along each
path (the score orders the tie and chooses nothing; each branch's place against the old gene's and its share of the
transcripts are rows of evidence); an id still listed at the target whose transcripts of a release given one other gene
holds more of is, within one assembly, a tie of the id and that gene; a gene at the identical place answers before a
shared identifier; the release distance between two carriers of an identifier and the richness of a gene's annotation
decide nothing. The harmonizer reads each
dataset at its own date by default (dated from its own features, where 0.1.3 read every feature at the target
release), and decides a feature's gene as Ensembl genes, so that a tie of a gene with a name in the database of the
output names and one without stays a tie (0.1.3 converted the feature to the named gene). The texts of the notes are
sentences about the row (in 0.1.3 the field ``reason`` held a code only), and a result can hold more notes and other
readings.

Measured on the benchmark repository's modest set, against 0.1.3 (3,073,659 lines with their truth, each judged by its
answer, the view ``best``): 0.2.0 is right on 95.48 % of them (0.1.3: 95.87 %), wrong on 9,869 (9,038) and
undetermined on 119,683 (108,488). Of the lines wrong, 840 more are lists dated, where the releases that fit a list are
not contiguous and the range of :py:meth:`idtrack.API.date_list` holds the releases between them too
(:ref:`limitation-dating`); without them, 0.2.0 is wrong on 8,877 lines and 0.1.3 on 8,886. 0.2.0 answers a gene on
10,568 lines where Ensembl's record names none and 0.1.3 answered nothing, which that truth cannot judge, and on 507
lines a tie of the right gene and a second one (rule D of :ref:`concept-ranking`: an id still listed whose transcripts
another gene holds more of). The view ``all`` lists, beside the answer, every gene a lower kind of statement names:
judged as an exact set, it is no longer the truth's genes on 21,663 lines that 0.1.3 had right, and on 21,260 of them
it holds every gene of the truth and more (:ref:`limitation-view-all`).

**The default call answers what a string denotes, its other meanings listed** (:ref:`the two questions
<reading-two-questions>`). With no release given, a string is read as before (at the target where the graph holds it
there, else at the latest release at which it does), and every meaning of it (:py:meth:`idtrack.graph.TheGraph.meanings`,
now for every string the graph links: the records of its issuers, else the genes Ensembl's history or an identical
place joins) that does not hold there and leads to other genes is listed in ``other_readings`` with its releases, once
per set of genes, and its note gives the years they span. A meaning whose search needs more than the search's budget
is listed without genes (``reason="not_followed"``, the note ``other_reading_not_followed``): a reading listed beside
an answer never changes the answer. A release, a range or ``"infer"`` is the other question, read as before.

**Identifiers inside other forms are read** (:ref:`reading-forms`): an isoform accession (``P04637-2``) as written
where Ensembl attaches the isoform at the release read (match prefix ``isoform``), else as its entry (match prefix ``isoform_entry``); a label that
embeds another database's identifier (``LOC7157``) as the identifier inside it, and a header
(``sp|P04637|P53_HUMAN``) as the accessions inside it, never a name or a number (match prefix ``embedded``); in 0.1.3
they were not found alone, and an isoform beside its entry in a batch was read as the entry's copy. Brackets that
enclose a whole identifier (``(CCDC198)``, ``<ENST00000269305>``) and backquotes are removed as
quotes are (match prefix ``punctuation``), and a graph holds a value of Ensembl's cross references written so
without them (a synonym ``(NOL1)`` is ``NOL1``); a spelling of a missing value as written (``<NA>``, ``#N/A``) is
changed by none of these rules.

**A string the graph reads is no copy of an item that names nothing, nor is a name of any release**
(:ref:`reading-rules`): in a batch, an item with a single-cell tool's suffix that the graph reads (``NKX2.2``, a synonym
of NKX2-2) beside an item the graph does not read at all (``NKX2``) is answered as alone, and so is a name of another release (``RNU6-16``, HGNC's symbol at
releases 68 to 72, beside ``RNU6``); in 0.1.3 each was the other item's copy.

**What is new:**

* **Graphs by name, fetched and checked** (:doc:`graphs`): ``idtrack fetch human`` and :py:meth:`idtrack.API.fetch`
  download a released graph of this version's catalogue into the repository and accept it only when the content
  digest computed from it is the catalogue's; ``idtrack graphs`` lists the catalogue and the repository;
  :py:meth:`idtrack.API.open` and every command take a graph by its name, without the network; the repository is
  ``-r``, else the environment variable ``IDTRACK_REPOSITORY``, else ``idtrack_cache``
  (:py:mod:`idtrack.catalogue`).
* **Every output carries its provenance** (:ref:`cli-outputs`): the version of IDTrack, the graph's organism, releases,
  format and content digest, the command, the options that change an answer and the time
  (:py:class:`idtrack.results.Provenance`, :py:meth:`idtrack.API.provenance`), as the comment lines of a table, a ``provenance`` object of a JSON file, a
  sheet of a workbook or ``uns["idtrack"]`` of an ``.h5ad`` file. ``idtrack convert`` writes the standard columns
  (:py:data:`idtrack.results.STANDARD_COLUMNS`) as TSV, JSON or a workbook, reads files with ``-f`` by their form, and
  ends with exit status 3 when fewer identifiers than ``--min-found`` are found and 4 with ``--fail-on-tie`` or
  ``--max-unresolved`` (:ref:`cli-exit-status`); the commands ``fetch``, ``graphs``, ``date``, ``join``,
  ``crosswalk``, ``harmonize`` and ``vocab`` are new (:doc:`cli`).
* **A gene id's whole life** (:doc:`genes`): :py:meth:`idtrack.API.gene_page` gives every version of a gene id with
  its releases and places, its names, the events between its own versions and those that link it to other ids before
  and after it, and the first release that no longer lists it (:py:class:`idtrack.results.GeneLife`), from the graph's
  stored look-ups.
* **The names of a gene id as a whole**: :py:meth:`idtrack.API.names_of` takes a gene id without its version too
  (every version's names; at a release, those of the version listed there), sorted by database, names before
  synonyms, name and first release.
* **A batch's table writes its own symbols**: the column ``symbol`` of :py:meth:`idtrack.results.ConversionTable.to_frame`,
  ``to_tsv`` and ``to_xlsx`` holds the organism's authority symbols of the answers' genes for a table made by
  :py:meth:`idtrack.API.convert_many`, with no mapping passed (a table read back from JSON leaves it empty).
* **The evidence of an answer is checked again**: :py:meth:`idtrack.API.verify_evidence` and ``idtrack verify
  --results`` find every row of evidence of a result again in the graph's stored tables and decide its answer again
  from the rows.
* **An answer says what decided it** (:ref:`concept-ranking`): ``result.decided_by`` (the kind of statement),
  ``result.record_answer`` (what Ensembl's gene record alone gives, beside every answer), ``result.agreement`` with
  the origins for and against, and ``result.evidence``, rows a program can check against the graph: the record's
  events with their scores and forks, the transcripts each gene holds at the target release (``Candidate.content``:
  ``(7, 8)``), the identical and the nearest place, the records of other databases. A gene the record reaches only
  across the mitochondrial genome and a nuclear sequence stays in ``record_answer`` and in the rows, which do not vote
  (the note ``mitochondrial_genome``).
* **One vocabulary for every output** (:doc:`glossary`): the tables of :py:mod:`idtrack.results` give every word with
  its meaning: :py:data:`idtrack.results.STATUSES`, :py:data:`idtrack.results.ROUTES` (what an answer rests on),
  :py:data:`idtrack.results.CHANGES` (what became of the identifier), :py:data:`idtrack.results.NOTE_CODES` with their
  tones and short titles, :py:data:`idtrack.results.REPORT_CLASSES`, :py:data:`idtrack.results.STEP_KINDS`, the reasons
  of a step with their titles (:py:data:`idtrack.results.STEP_REASON_TITLES`). A result has the fields ``route`` and
  ``change`` beside its ``status``, and each candidate ``route``, ``links`` and its places; ``result.genes``,
  ``result.gene`` and ``result.target`` give the answer's genes and target directly, and ``result.answer_genes`` and
  ``result.genes_read`` the genes of the answer and the genes read it rests on.
* **A batch's provenance**: ``convert_many`` gives the version of IDTrack, the graph's content digest and the options
  of the call (:py:class:`idtrack.results.Provenance`).
* **Every answer says what happened, in words** (:doc:`notes`): ``result.change`` names in one word what became of the
  identifier (``unchanged``, ``renamed``, ``reassigned``, ``replaced``, ``split``, ``merged``, ``retired``), and each
  note's text is a sentence with the row's own identifiers, genes and releases (one per gene of a tie), the warnings
  before the facts. A conversion builds the path of every candidate for its notes, whether or not ``explain`` is asked
  (:ref:`known-costs`).
* **No answer depends on the clock** (:ref:`limitation-budget`): a search is bounded by a budget of search states,
  the steps of its own work (10,000,000 by default: every search measured on the released graphs ends under it), so
  the same asking gives the same result, or stops at the same state with the same words, on every machine. In 0.1.3
  a search also stopped after 30 seconds, so an asking near that limit answered on one machine and raised on another;
  ``budget_seconds`` is now a limit you give knowingly, and only its error states a time.
* **Deciding by kinds of statement, with rows of evidence, costs time**: every conversion reads, for each gene read,
  the record, the content and the place at the target release and keeps their rows of evidence, and the default call
  converts each other meaning of a string once more for the reading listed beside its answer; :doc:`performance` gives
  what a conversion and a batch cost with this version.
* **Readings offered beside the answer** (:ref:`reading-offered`): a name that is also another gene's synonym at the
  release read (``MCM2``, ``TAZ``), a date a spreadsheet made of a symbol (``1-Mar``) and a Greek letter (``IL-1β``)
  are reported in ``result.other_readings`` with a note; the answer stays that of the string as read.
* **The graph's evidence, by look-up** (:py:class:`idtrack.TheGraph`): the events of Ensembl's gene history with
  their fork and merge groups (:py:meth:`~idtrack.TheGraph.gene_events`), the versions of an id listed at a release
  (:py:meth:`~idtrack.TheGraph.versions_at`), who holds a transcript or translation at a release and what a gene holds
  (:py:meth:`~idtrack.TheGraph.holders_of_part`, :py:meth:`~idtrack.TheGraph.parts_of`), the genes at a place, carried
  by Ensembl's mapping of the assemblies or not (:py:meth:`~idtrack.TheGraph.genes_at_place`,
  :py:meth:`~idtrack.TheGraph.genes_overlapping`, :py:meth:`~idtrack.TheGraph.place_class`,
  :py:meth:`~idtrack.TheGraph.assembly_relation`), each a binary search in a sorted table of the graph file, with the
  values :py:class:`idtrack.graph.Event` and :py:class:`idtrack.graph.Holder`; the events of transcripts and
  translations whose stable id changes, at their own level (:py:meth:`~idtrack.TheGraph.part_events`); the records of
  other databases with the genes that hold them, whether each is the gene's own, and the label on each record's row
  (:py:meth:`~idtrack.TheGraph.keys_of`, :py:meth:`~idtrack.TheGraph.holders_of_key`,
  :py:meth:`~idtrack.TheGraph.record_of_label`); the meanings of a label over the releases
  (:py:meth:`~idtrack.TheGraph.meanings`). The build writes these tables (:py:mod:`idtrack.build.stored`): a record is
  one key whatever its spelling, as the build measures from Ensembl's rows, and the graph's record states how every
  database spells its identifiers (:py:attr:`idtrack.graph.GraphRecord.identifier_schemes`).
  :py:func:`idtrack.graph.census.census` counts, for the gene ids the snapshot release no longer lists, where each kind
  of statement can speak; the graph's record holds the count (:py:attr:`idtrack.graph.GraphRecord.census`). A look-up
  that takes a release refuses one that is not the graph's (:py:class:`idtrack.errors.UnknownReleaseError`).
* **The facts of the genes are stored with the graph**: the first question about a copy of a gene no longer computes
  the facts of every gene of the graph (about 10 s and 0.8 GB in human, 9 s and 0.7 GB in mouse, once per process); each
  gene's facts are read when it is counted.
* **Reading the files people have** (:doc:`dating`): :py:func:`idtrack.read_gene_list` reads a 10x feature file or
  matrix folder (with counts), a 10x ``.h5``, an AnnData ``var``, a GEO series matrix, a GMT file, a table or a plain
  list, without a graph, and says which column holds what; rows of another 10x feature type are kept apart.
* **Dating a list** (:doc:`dating`): :py:meth:`idtrack.API.date_list` gives the range of releases a list fits alike,
  dating its Ensembl ids and its names apart, and says in words when a list cannot tell its release; on the command
  line ``idtrack date`` (:doc:`cli`).
* **Reading at a range of releases**: ``from_release`` takes a :py:class:`idtrack.releases.ReleaseRange` or
  ``"infer"``; where the answers differ inside the range, the answer is the tie of them with the note
  ``answers_differ_in_range``. :py:func:`idtrack.releases.in_use` gives the releases a list written in a year can be at;
  :py:func:`idtrack.releases.archive_site` the archive site of a release (the shipped table of release dates gains
  each release's site). On the command line: ``idtrack convert --from-release 74-75``, ``--from-release infer``,
  ``--from-year 2014`` and ``idtrack releases --year 2014``.
* **Two lists joined, with a report** (:doc:`joining`): :py:meth:`idtrack.API.join` and ``idtrack join`` read each
  list at its own date, carry every feature to one release and join features whose answers share a gene; beside it,
  what exact matching by gene id, by symbol and by both, and the release-aware walk of Ensembl's record, do with each
  feature, its class (``kept``, ``lost_by_id``, ``lost_by_symbol``, ``restored``, ``another_gene_by_symbol``,
  ``merged_in_list``, ``tie``, ``unresolved``, ``not_found``), the counts by features and by molecules, one self-contained HTML
  page and the sentence a Methods section prints (:py:mod:`idtrack.report`); the report is written as JSON and read
  back (:py:meth:`idtrack.results.JoinReport.to_dict`, ``from_dict``; ``idtrack join --format json``).
* **What became of a whole release** (:doc:`crosswalks`): :py:meth:`idtrack.API.crosswalk` and ``idtrack crosswalk``
  give every gene id of one release with its class at another (``same``, ``replaced``, ``merged_into_present``,
  ``split``, ``restored_by_transcript``, ``inferred``, ``retired``, ``tie``), the conversion's words beside it;
  ``tools/make_crosswalks.py`` writes them as the files a release attaches. Tables are written as TSV with their
  provenance, or as Parquet with the new extra ``parquet`` (``pip install "idtrack[parquet]"``); a crosswalk also as
  JSON, read back by :py:meth:`idtrack.results.Crosswalk.from_dict`.
* **Onto a model's vocabulary** (:doc:`vocabularies`): :py:meth:`idtrack.API.map_to_vocabulary` and ``idtrack vocab``
  carry a dataset's features onto a vocabulary's tokens at the vocabulary's release, with a written rule for features
  that reach several tokens (``ties``: ``none``, ``split``, ``each``); :py:meth:`idtrack.results.VocabularyMap.apply` sums a
  dense or sparse matrix into the vocabulary's order with the mask of the tokens measured;
  :py:meth:`idtrack.API.vocabulary_card` gives a vocabulary's digest, dating, the fates of its tokens and the genes
  two tokens reach.
* **Seven more organisms** (:doc:`organisms`): rat (``rat``), zebrafish (``zebrafish``), common marmoset
  (``marmoset``), chimpanzee (``chimpanzee``), gorilla (``gorilla``), rabbit (``rabbit``) and grey mouse lemur
  (``"mouse lemur"``), each with every assembly Ensembl published for it from release 48, its externals configuration
  and its symbol databases (RGD's for rat, ZFIN's for zebrafish, VGNC's and HGNC's for the primates and HGNC's for
  rabbit). The catalogue lists their graphs beside those of the five other organisms: ``idtrack fetch rat``.
* **One assembly under several of Ensembl's codes**: an entry of the organism table may list ``Filings``, the releases
  at which Ensembl filed the assembly under another code or name (rabbit's OryCun2.0 is ``_3`` at 60 to 72 and ``_2``
  from 73); :py:func:`idtrack.organisms.filings`, :py:func:`~idtrack.organisms.db_suffixes` and
  :py:func:`~idtrack.organisms.core_db_release`, and :py:func:`~idtrack.organisms.db_suffix` and
  :py:func:`~idtrack.organisms.assembly_name` take a release.
* **History**: a mapping session of Ensembl's with no event between two different ids, whose recorded releases are no
  pair of consecutive releases, is placed by its version changes (rat's session recorded as 109 to 109); the
  builder's page states how sessions are placed (:doc:`reference/build`).
* **A release without cross references** (:ref:`limitation-no-cross-references`): Ensembl's tables of marmoset release
  105 hold none; the build reads them (empty tables are read as such), says that the release has no cross references
  at Ensembl, and the self-test of external identifiers checks that the graph holds none there.
* **Seven tutorials replace the nine of 0.1.3** (:doc:`tutorials`), from the two questions to the externals
  configuration, each written by one command that runs it on the released graphs.
* **The harmonizer records what it did** (:doc:`harmonization`): each dataset is read at its own date (a release, a
  range, ``"infer"`` or a year of writing per dataset); the merged object holds where each feature was measured
  (``varm["idtrack_measured"]``) and the provenance (``uns["idtrack"]``: the version, the graph's digest, each
  dataset's reading and counts, the options); ``var`` holds each feature's conversion columns (``idtrack_read_at``,
  ``idtrack_route``, ``idtrack_change``, ``idtrack_decided_by``, ``idtrack_agreement``, ``idtrack_class``,
  ``idtrack_record_answer``, ``idtrack_candidates``, ``idtrack_notes``) and the rule of a tie (``idtrack_tie``);
  two options, off by default, take one gene of a tie by a written rule (``take_transcript_holder``,
  ``take_nearest_successor``); :py:meth:`~idtrack.harmonize.HarmonizeFeatures.report` counts the features by status,
  tie, option and route, by features and by counts; ``idtrack harmonize`` takes ``infer``, ranges, ``--from-year``,
  the options and ``--report``. The result cache's format rises: earlier caches are converted again.


0.1.3 (2026-11-30)
------------------

**What you must do:** nothing. Conversions, graphs and file formats are those of 0.1.0 to 0.1.2
(:py:data:`idtrack.settings.RULES_VERSION` is unchanged); graphs built with 0.1.0 to 0.1.2 are read, and their answers
are the same.

**Answers that change:** none.

**What is new:**

* **The dates of Ensembl's releases** (:doc:`releases`): the month and the year Ensembl published each release, as
  Ensembl states them (no day), from a table that ships with the package; no network, no graph.
  :py:func:`idtrack.releases.release_date` (a :py:class:`idtrack.ReleaseDate`, with ``text``, ``May 2012``, and
  ``iso``, ``2012-05``), :py:func:`~idtrack.releases.release_dates`, :py:func:`~idtrack.releases.releases_in` (the
  releases of a year) and :py:func:`~idtrack.releases.provenance` (the two sources, their sha256, and where they
  disagree); :py:meth:`idtrack.API.release_dates` for the releases of a graph; the command ``idtrack releases``
  (:doc:`cli`). ``idtrack info`` names the dates of the graph's first and last release
  (``releases: 91 (December 2017) to 115 (September 2025), snapshot 115``; it wrote ``releases: 91 to 115 (snapshot
  115)``); ``idtrack info --json`` is unchanged.
* **The name IDTrack** in every text a person reads: the package's messages and help texts (a file that is no graph
  "cannot be read as an IDTrack graph file"; the help sets the commands it names in backticks), its docstrings, the
  README and these pages. ``idtrack`` stays where it is code: the package, its import and its command, file names, and
  the program's name in what it prints (``idtrack 0.1.3`` of ``--version``, the prefix ``idtrack: error:``).
  ``idtrack info`` writes ``built by: IDTrack <version> (commit <commit>), <date>`` (it wrote ``built by: idtrack``). A
  graph built from a source folder records its version as ``none: built from a source folder, not an installed
  IDTrack``; a graph built earlier keeps the text it recorded. Codes, statuses, reasons, error classes
  (``IdtrackError``) and field names are unchanged.
* **The documentation's look:** the theme furo, in the colours of IDTrack's web app (light and dark, as your system or
  the switch at the top of each page sets it) and its three faces (Inter, Source Serif 4 and JetBrains Mono, served
  with the pages); the first page is the documentation's own, with the logo, and the page ``readme.html`` is gone (its
  text is the first page).
* **The documentation's content:** a page :doc:`comparison`, which sets IDTrack beside the tools people use for the
  same questions (Ensembl's REST service, BioMart, g:Profiler, MyGene.info, UniProt's ID mapping, R and Python packages
  such as ensembldb, pyensembl, limma and Seurat), each asked the same lines and judged by the same truth in the
  benchmark repository. :doc:`limitations` counts each limitation in the benchmarks where they measure it, has four
  entries more (a name that another source gives another gene, the successors of a split whose best answer does not
  look at the old place, MGI's symbols of mouse releases 48 to 54 that are Havana ids, miRBase's names on miRNA genes
  only), and its entry on numbers covers every string of digits (numbers that several numbering schemes share).
  :doc:`reading` lists more forms that are not read (``GeneID:7157``, ``7.157e+03``, ``07157``, letters of other
  scripts, brackets, emoji and spaces inside an identifier, the remains of a terminal's escape sequence; the reading is
  that of 0.1.2). The tutorials are run with this version.
* **Where a list comes from, said exactly:** a list none of whose strings counts at any origin is refused by
  ``API.source_inference`` and ``API.infer_source`` with "None of the 1 identifiers
  counts at any origin, so their source cannot be inferred: a string counts only where the graph reads it as an
  identifier, never where it is only a synonym." (it said that the strings were not in the graph, which is not so of a
  string the graph reads only as a synonym); the warning on the strings a list does not use says the same, and the
  field ``not_found`` of :py:class:`idtrack.results.SourceInference` is described as what it counts, the strings that
  count at no origin. The refusal is raised where it was, as an ``UnknownIdentifierError``.


0.1.2 (2026-11-24)
------------------

**What you must do:** nothing. Conversions, graphs and file formats are those of 0.1.0 and 0.1.1
(:py:data:`idtrack.settings.RULES_VERSION` is unchanged, so a harmonizer's result cache stays valid); graphs built
with 0.1.0 or 0.1.1 are read, and their answers are the same.

**Answers that change:** none.

**What changed:**

* **On PyPI.** ``pip install idtrack`` installs this version (``pip install "idtrack[harmonize]"`` with the
  harmonization extra); PyPI's earlier release, 0.0.5, had another API.
* **The documentation** is reorganized: a short :doc:`usage`; pages of their own for the :doc:`cli`, for
  :doc:`concepts` (the graph, history travel, bridges, ranking, ties, statuses and reasons, and a table that maps the
  statuses of a conversion, the bins of ``API.classify`` and the harmonizer's statuses onto each
  other), :doc:`reading`, :doc:`limitations`, :doc:`organisms`, :doc:`databases`, :doc:`harmonization` and
  :doc:`performance`; the :doc:`reference/index` one page per module, after an overview of the public API; the
  tutorials in the order a reader needs them (the externals configuration after the API). The tutorials' numbers of
  time, size and memory are those of this version. Links to the old pages change: the reference is
  ``reference/index.html`` (was ``reference.html``), and the tutorial notebooks are renumbered (``02_prepare_new_external_yaml``
  is ``06_prepare_new_external_yaml``; ``03`` to ``06`` are ``02`` to ``05``).
* **Messages and docstrings.** The texts of some messages, log lines and descriptions
  (:py:data:`idtrack.results.MATCH_PREFIXES`, :py:data:`idtrack.results.READING_REASONS`) say their rule in words
  where they cited internal reference numbers, and the text of ``punctuation`` names every mark that is removed; codes,
  statuses and reasons are unchanged.
* ``idtrack --help`` prints the version on a line of its own.


0.1.1 (2026-11-23)
------------------

**What you must do:** nothing. Conversions, graphs and file formats are those of 0.1.0: a graph built with 0.1.0 is
read by 0.1.1 and one built with 0.1.1 by 0.1.0 (the loader checks the graph format, the organism table and the
selection of external databases, not the package version; a graph's record names the version that built it,
``api.describe().package_version``).

**What changed:**

* **The command line works** (:doc:`cli`). ``idtrack build <organism> <release> --repository <folder>`` builds a graph
  (as :py:meth:`idtrack.API.build`, making the folder), ``idtrack verify <graph file>`` checks a graph file (its
  format and record, and its content against the digest it records; with ``--repository``, also the self-tests of
  :py:class:`idtrack.checks.GraphChecks` against its tables), ``idtrack info <graph file>`` shows what it holds
  (:py:meth:`idtrack.API.describe`, ``--json``), and ``idtrack convert <graph file> <identifiers>`` converts (one line
  per identifier, or ``--json``; ``--file`` reads a list). ``idtrack`` without a command prints its help. Errors of
  IDTrack exit with status 1 and one line on standard error.
* **Setting up.** ``SETUP.md`` at the root of the repository: install, configure, build and check graphs, use, test,
  release; one ``Makefile`` with working targets (``make`` lists them).
* **Documentation.** The documentation builds with every warning an error and every cross-reference to an ``idtrack``
  name checked; it is published by Read the Docs. The installation page says what Python 3.15 needs (HDF5 and a C
  compiler for h5py).


0.1.0 (2026-11-23)
------------------

This version changes what conversions return where 0.0.5 returned wrong genes, how graphs are stored, the layout of
the package and its whole API. Graphs and table caches of 0.0.5 are not read.

What a user of 0.0.5 must do
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Build your graphs again.** Graph files of 0.0.5 (``graph_<organism>_min<a>_max<b>_narrow.pickle``) and its table
  cache (``<organism>_assembly-<key>.h5``) are not read; :py:meth:`idtrack.API.build` builds the graph from Ensembl's
  tables (downloaded again) and writes the new files beside the old ones, which you can then delete. How long that
  takes and how much memory it needs: :doc:`performance` (0.0.5 needed up to 11 hours and 65 GB for human).
* **Use Python 3.12 to 3.15** (3.9 to 3.11 are no longer supported).
* **Bring your code to the new API.** The calls of 0.0.5 and their replacements:

  .. list-table::
      :header-rows: 1
      :widths: 45 55

      * - 0.0.5
        - 0.1.0
      * - ``API(local_repository=...)``, then ``api.build_graph(...)``
        - :py:meth:`idtrack.API.build` (organism, snapshot release, local repository) or :py:meth:`idtrack.API.load`
          (a graph file); ``API(graph)`` wraps a graph in memory
      * - ``api.convert_identifier(...)``, ``strategy=``
        - :py:meth:`idtrack.API.convert`, one search: ``result.view("best")`` and ``result.view("all")``
      * - ``convert_identifier_multiple``
        - :py:meth:`idtrack.API.convert_many`
      * - the flags ``no_corresponding``, ``no_conversion``, ``ambiguous`` of a result
        - ``result.status`` and ``result.reason`` (:ref:`concept-statuses`)
      * - ``the_path`` (untyped edge lists)
        - ``convert(..., explain=True)``: ``result.path`` (:ref:`concept-explained-path`)
      * - ``classify_multiple_conversion``, ``binned_conversion_summary``, ``print_binned_conversion``
        - ``API.classify``, ``API.classification_summary``
      * - ``graph_releases``, ``list_ensembl_releases``
        - :py:meth:`idtrack.API.releases`
      * - ``valid_final_databases``, ``list_external_databases``, ``list_external_databases_by_assembly``,
          ``external_database_forms``
        - :py:meth:`idtrack.API.final_databases`, :py:meth:`idtrack.API.external_databases`,
          :py:meth:`idtrack.API.databases_by_assembly`, :py:meth:`idtrack.API.database_forms`
      * - ``infer_identifier_source`` (modes ``ensembl_release``, ``assembly_ensembl_release``)
        - ``API.infer_source`` (``release``, ``assembly_release``) and
          ``API.source_inference``
      * - ``resolve_organism`` (with the network), ``list_genome_assemblies``
        - :py:meth:`idtrack.API.ensembl_organism`; the assemblies are in :py:meth:`idtrack.API.describe`
      * - ``get_database_manager``, ``API.track``
        - :py:meth:`idtrack.API.database_manager`; the engine is ``idtrack.engine.Track(graph)``
      * - the class ``DB``
        - :py:mod:`idtrack.organisms` (the organism table), :py:mod:`idtrack.ids` (the vocabulary),
          :py:mod:`idtrack.settings`
      * - ``TrackTests``, ``build_graph(..., return_test=True)``
        - :py:class:`idtrack.checks.GraphChecks` (``GraphChecks(graph, database_manager)``), checks returning
          :py:class:`idtrack.checks.CheckResult`
      * - ``Track.search_budget_*``, ``Track.non_bridging_databases``, ``TheGraph.genes_at_once_threshold``,
          ``TheGraph.cache_sizes``
        - :py:class:`idtrack.settings.SearchSettings` and :py:class:`idtrack.settings.GraphSettings`
          (``API.load(path, search=..., graph_settings=...)``); network settings with
          :py:func:`idtrack.settings.configure_ensembl`

  Arguments have one name per concept in every call: ``snapshot_release`` (was ``ignore_after``,
  ``graph_last_ensembl_release``), ``first_release`` (``ignore_before``), ``to_release``
  (``target_ensembl_release``), ``release`` (``ensembl_release``, ``ens_rel``), ``organism`` (``organism_name``),
  ``identifier``/``identifiers`` (``from_id``, ``identifier_list``, ``dataset_ids``), ``final_database``
  (``to_database``), ``allow_bridges`` and ``bridge_limit`` (``go_external``, ``jump_limit``), ``assembly``
  (``genome_assembly``), ``forms`` (``form_list``), ``database_manager`` (``db_manager``), ``progress`` (``verbose``
  of the self-tests), ``verbosity`` (``verbose_level`` of the harmonizer), ``from_release_by_dataset`` and
  ``from_database_by_dataset`` (``source_releases``, ``source_databases``), ``features`` of
  ``unify_multiple_anndatas`` (``mode``).
* **Pin the snapshot release** in scripts (``API.build("homo_sapiens", 115, local_repository)``) rather than building
  at :py:meth:`idtrack.API.ensembl_organism`'s latest release, which changes with every Ensembl release.
* **Expect other answers where 0.0.5 was wrong** (below). Results of 0.0.5 that you keep cannot be reproduced with
  this version; record the version with your results.

Answers that change, and why
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Where an identifier is read:

* **The starting release.** Without ``from_release`` an identifier is read at the target release where it exists
  there, else at the latest release at which it exists (:ref:`reading-starting-release`). 0.0.5 read it at the
  *oldest* period in which it existed, so that a current human gene id without version converted to another gene in
  2,557 of 78,899 cases (``NFYA`` to ``NFYB``), and 17 % of human NCBI gene ids and 1 to 2 % of symbols returned the
  wrong gene.
* **One release decides what a string means and where it is read**, and an identifier exists at a release only on the
  assembly that serves it; a meaning the string has at other releases only is reported in ``other_readings``, not
  answered (0.0.5: human ``RNR1`` to release 90 answered NR4A2, whose synonym it is, where it was MT-RNR1's symbol).
* **A** ``from_release`` **at which the graph does not hold the identifier** is no longer ignored silently: the API
  reads the identifier where the graph holds it and says so (``reason == "read_at_another_release"``,
  ``from_release_fallback``); the engine raises :py:class:`idtrack.errors.InactiveAtReleaseError`.
* **The string is read as typed and cleaned of what a person did not mean** (:ref:`reading-cleaning`): invisible
  characters, Unicode forms, quotes and trailing punctuation are removed and the match says so (0.0.5: ``ADORA3;``
  answered another gene); a missing value (``nan``, ``NA``, ...) is never a gene (0.0.5: ``nan`` answered SCN11A, and
  the harmonizer summed a ``nan`` column into it); the graph's bookkeeping (``synonym_id::TP53``,
  ``ENSG00000141510.Void``) is refused (0.0.5: TP53BP1 and TP53); nothing is cut off a string (0.0.5 cut a dash or
  underscore suffix: ``SNORD116_10`` became ``SNORD116``, 10,506 human ids resolved to another gene).
* **Mouse symbols in one letter case** (``AR``, ``CCK``) are read first as MGI symbols without letter case where that
  names one gene (0.0.5: the exact synonym of another gene won, 145 such symbols).
* **Names made unique by single-cell tools** (``SRF.1`` beside ``SRF`` in a batch) are copies of the name they repeat,
  and alone are not read into another gene's synonym (0.0.5: ``SRF.1`` answered SPATA6).
* **Versions.** A version of an Ensembl id that the graph does not hold is ``unknown_version`` with the versions there
  are (0.0.5 answered the gene of the id without version); a version newer than the graph is read as the latest. An
  accession's version is read where Ensembl attached it, and UniProt's entry versions, which count edits of the
  record, are not judged (:ref:`reading-accession-versions`). Transcript and translation ids without version are found (none
  was in 0.0.5).

How the answer is chosen:

* **Ties are ties, in a stated order.** Candidates equal in all evidence are all the best answer (``tie``), in
  ascending order of gene and target id; 0.0.5 gave them in an order that changed with Python's hash seed, so the
  first target could be another gene in the next run (:ref:`concept-ties`).
* **A target in a database is an id of the gene answered.** Where no gene of the best answer has an id in
  ``final_database``, the result is those genes (``no_target``), never a lower-ranked gene's id (0.0.5: pig ``PSME1``
  to ``VGNC Symbol`` answered ``DCAF11``, the symbol of another gene; 648 such lines over three releases per
  organism, and the harmonizer moved the feature onto that gene).
* **Ensembl's display name of a gene ranks before the number of databases** that name it (:ref:`concept-ranking`);
  genes that numbering schemes attach one number to tie rather than being ranked by how many databases attach it;
  Ensembl's score 0 is no score (0.0.5 counted it as 1, the best).
* **Copies of genes** on alternative loci, patches and LRG records are set apart (``alternative_locus_genes``) when a
  gene of the reference sequence is reached, and every id of an LRG record answers the gene it describes; a queried
  gene id that exists at the target release is its own answer, and the gene a transcript or translation id is read as
  is never set apart; the X copy of a pseudoautosomal gene answers its name, the Y copy set apart (0.0.5: a tie).

How the history is followed:

* **Ensembl's id history is checked against the ids of each release** when a graph is built; a session recorded with
  wrong releases is placed where its ids change, and one that fits no pair of releases stops the build (0.0.5:
  1,123 pig gene ids converted to ids that do not exist at the target).
* **A step between the mitochondrial genome and a nuclear sequence is not followed** (rhesus ``MT-ND1`` of release 97
  answered an unnamed gene of chromosome 8; it now answers the mitochondrial ``ND1``).
* **A bridge is evidence of a lineage only where an id leaves one gene for another at the same place**
  (:ref:`concept-bridges`): never through a synonym, a family label or an id that several genes carry (0.0.5: a
  retired rhesus id answered three SNORD59 genes on other chromosomes through a shared label).
* **The search is bounded**: every state is visited once and a call has a budget (0.0.5 enumerated paths: some
  conversions ran for more than 40 minutes, and ``strategy="best"`` raised ``unexpected!2`` for 2.7 % of mouse gene
  ids).
* **A conversion to a release of an earlier assembly returns that assembly's ids** (0.0.5: none, e.g. 0 of 2,981
  mouse symbols at release 102), and ids are returned as their database wrote them at the target release.

What the graph holds of external databases (:doc:`databases`):

* **One database name means one kind of identifier**: the labels of a database whose labels and accessions Ensembl
  names alike take a name of their own (NCBI's symbols are ``NCBI gene (formerly Entrezgene)``, so converting to
  ``EntrezGene`` returns NCBI's gene numbers, not numbers and symbols as a tie).
* **A selected database is read under every name Ensembl filed it under** (RefSeq's accessions were ``RefSeq_dna`` up
  to release 63): 0.0.5 read only today's names, so identifiers of earlier releases were read at their latest release
  and carried back to another gene, or not found.
* **Every gene's display name at every release is a name of the gene**, whatever the selection (0.0.5: every pig name
  of releases 56 to 60 and every rhesus name of 48 to 60 was missing).
* **An Rfam label names only the gene whose display name it is** (``5S_rRNA`` named 531 human genes; Ensembl names
  10 with it), and an Rfam accession is never a bridge; miRBase names are on miRNA genes only, and an entry on genes
  at several loci is left out.

Lists and datasets:

* ``API.source_inference`` (new) and ``API.infer_source`` count each distinct identifier
  once, read as it was at each release (0.0.5 read every name as at the last release: 23 of 32 symbol tables of
  published single-cell studies were placed at 115), and answer the band of origins the list cannot tell apart.
* **The harmonizer** (:doc:`harmonization`): the final-database column never holds an Ensembl id (0.0.5: 58 % of pig
  rows converted to VGNC symbols had one there, unflagged); each dataset is converted on its own (0.0.5 deleted an id
  that was n-to-1 in one dataset from every dataset: 12 % of the counts of two pig datasets were lost); its result
  cache is keyed by the graph's content and :py:data:`idtrack.settings.RULES_VERSION`, not by the package version.

New
~~~

* **Typed results** (:py:class:`idtrack.results.ConversionResult`, frozen dataclasses with strict JSON ``to_dict()``
  and ``from_dict``): every candidate with its ranking record, ``status``, ``reasons``, ``match``, ``from_release``
  and whether it was inferred, ``other_readings``, ``alternative_locus_genes``, ``no_target_genes``,
  ``known_versions``, ``error``; ``decided_by`` names the criterion between the best answer and the runner-up.
* **The explained path** as data (``explain=True``): nodes, steps, every bridge considered with its rule, refused steps.
* **Batches** that never stop on one identifier's error, check every item first, convert each distinct identifier
  once, and accept any sequence of strings.
* ``from_database`` (read an identifier as an id of one database), :py:meth:`idtrack.API.genes_named` and
  :py:meth:`idtrack.API.names_of` (names per database and release), :py:meth:`idtrack.API.describe` (what a graph
  holds, offline), ``API.reason_text``.
* **One error hierarchy** (:py:mod:`idtrack.errors`): every error is an :py:class:`idtrack.errors.IdtrackError`; a
  caller's mistake is an :py:class:`idtrack.errors.InputError` naming the argument and the valid values (also a
  ``ValueError``, or a ``TypeError`` for a wrong type).
* **Graph files** are one ``.npz`` archive of arrays and JSON (no pickle: loading executes no code), named
  ``graph_<organism>_assembly<key>_min<first>_max<snapshot>.npz``, with one record of what the graph is and what built
  it, and a content digest; a graph is deterministic (built twice, the same digest). Loading needs no table and no
  network (0.0.5: 206 s and 35 GB for human). A file that holds another graph than the one asked for raises
  :py:class:`idtrack.errors.GraphMismatchError` (0.0.5 loaded it silently). The graph holds every gene version's place.
* **Tables** are stored one file per table, written atomically, named by what they depend on; a read-only repository
  serves what it holds.
* **Access to Ensembl** (:ref:`ensembl-access`): ``IDTRACK_ENSEMBL_ACCESS`` (``auto`` or ``https``), the same tables
  either way; retries with timeouts; a failed request is an error, never read as "absent" (0.0.5 dropped such releases
  silently); the HTTPS dumps are decoded as MySQL loads them (0.0.5 split or dropped rows with escaped tabs and
  newlines).
* **Organisms**: rhesus and cynomolgus macaque, beside human, mouse and pig, declared in one table
  (:py:data:`idtrack.organisms.ORGANISM_TABLE`; :doc:`organisms`) with short names (``"human"``, ``"pig"``, ...); the
  shipped externals configurations list Ensembl releases up to 116.
* **Harmonization**: ``merge="sum"`` or ``"flag"``, ``keep_unconverted``, ``from_release_by_dataset``,
  ``from_database_by_dataset``, ``api``; ``conversion_report``, ``feature_table``, ``output_plan``; every ``var`` and
  ``obs`` column kept by :py:meth:`idtrack.harmonize.HarmonizeFeatures.unify_multiple_anndatas`, ``X`` keeping its
  dtype (`#85 <https://github.com/theislab/idtrack/issues/85>`_). Harmonization is the ``harmonize`` extra.
* **pandas 3** is supported, with pandas 2.3 (`#86 <https://github.com/theislab/idtrack/issues/86>`_); Ensembl REST
  errors name the URL and the timeouts (`#84 <https://github.com/theislab/idtrack/issues/84>`_); a graph of an older
  snapshot release is built with ``API.build(organism, <release>, local_repository)``
  (`#71 <https://github.com/theislab/idtrack/issues/71>`_).
* **Dependencies**: pandas 2.3, numpy 2.1, h5py 3.11, networkx 3.2, PyYAML 6.0.2, PyMySQL 1.1.1, tqdm 4.66.3,
  requests 2.33.0, urllib3 2.8.0 at least; anndata 0.13 and scipy 1.14 with the ``harmonize`` extra
  (``pyproject.toml`` gives the reason of each floor).
* The version is read from the installed package's metadata (``idtrack.__version__``); the package is marked
  Production/Stable.

Removed
~~~~~~~

* The external-database mappers (the wrappers of MyGene, g:Profiler, gget, BioMart and the ortholog alignment, with
  their extras ``external-mappers``, ``ortholog``, ``embeddings`` and ``all-external``), the connection bridge
  (``ConnectionBridge`` and PySocks: graphs build over Ensembl's HTTPS dumps where MySQL is blocked), and the folder
  ``reproducibility/`` (the manuscript's notebooks and scripts are at the tag ``manuscript-2026-03``).
* Of the API: ``build_graph``'s ``calculate_caches`` and ``assembly`` (a graph is built on the organism's assembly
  order), ``calculate_graph_caches``. Of the engine ``Track``: ``deprioritize_lrg_genes``, ``reduction``,
  ``remove_na``, ``score_of_the_queried_item``, ``version_info``, ``get_possible_paths``, ``calculate_node_scores``,
  ``from_graph``; ``Track`` is no longer importable from ``idtrack`` itself.
* Of ``TheGraph``: ``combined_edges``, ``combined_edges_genes``, ``combined_edges_assembly_specific_genes``,
  ``get_active_ranges_of_id``, ``node_trios``, ``lower_chars_graph``, ``node_name_alternatives`` (use
  :py:meth:`idtrack.graph.TheGraph.combined`, :py:meth:`idtrack.graph.TheGraph.active_ranges`,
  :py:meth:`idtrack.graph.TheGraph.trios`, :py:meth:`idtrack.graph.TheGraph.resolve_name`), ``is_latest``,
  ``is_frozen`` and the other members nothing but the tests used.
* Of ``DatabaseManager``: the version-info and relation-archive tables and their functions, ``tables_in_disk``,
  ``file_name``, ``available_tables_mysql``, ``get_release_date``, and the table cache functions of 0.0.5
  (``export_disk``, ``read_exported``, ``repack_hdf5``); ``GraphMaker.initialize_downloads`` and
  ``update_graph_with_the_new_release``.
* Of the harmonizer: ``get_idtrack_matchings_for_all_datasets``, ``dict_n_to_1``, ``unified_matching_dict``,
  ``multiple_ensembl_dict``, the ``removed_*``/``kept_*`` diagnostics, ``conversion_failed_identifiers``,
  ``debugging_variables``.
* The fields ``Database Index`` and ``Potential Synonymous`` of the externals YAML files (never read; files that
  still have them load as before).

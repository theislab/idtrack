.. _time-and-memory:

===============
Time and Memory
===============

.. include:: performance/values.inc

What building, fetching, loading and converting cost, for human, mouse, pig and the two macaques, snapshot release 116,
the window from each organism's first release and the shipped externals configurations; the other organisms follow in
:ref:`time-and-memory-other-organisms`. Other pages point here; the tables and the numbers of this page are written by
``tools/measure_performance.py`` (``tools/README.md``) from its measures on a Linux server, and nothing on it is typed
by hand.

.. csv-table::
    :file: performance/organisms.csv
    :header-rows: 1
    :stub-columns: 1

How each row is measured, each measure in a process of its own:

* **Build** and **peak memory**: two builds of each graph by :py:meth:`idtrack.API.build`, each in a new process on two
  cores. The **first build** finds in its local repository only Ensembl's own tables (``ens<release>_mysql_*``, linked
  from a repository in which the graph was built) and computes every table derived from them: among them the cross
  references of every release, read once into the rows of the links, and the filing of the databases. The **build
  with the derived tables stored** runs again in the same repository (``rebuild=True``) and makes the graph from the
  tables the first build left. A first build also downloads the tables it reads, which depends on the network. Run a
  long build where it may run for hours (a batch job, ``nohup``); an interrupted build starts again from the tables
  already downloaded or derived. The two builds give one content digest.
* **Tables on disk**: the table folders of the local repository after the first build: Ensembl's tables the build
  reads and the tables derived from them.
* **Graph file**: the size of the graph's file. Two builds give files whose sizes differ by a few bytes (the record
  holds the build's date) and the same content digest.
* **Fetch**: a fetch from a mirror folder into an empty repository (:py:func:`idtrack.catalogue.fetch`, as
  ``idtrack fetch <organism> --from <folder>`` does): the copy of the file, the load of the graph and the computation of
  its content digest (the check that accepts it), the median of three runs, each in a new process. A download from the
  release's assets adds the transfer of the file's size, which depends on the network.
* **Load** and **memory**: :py:meth:`idtrack.API.load` in a new process with the file in the operating system's cache,
  the lower median of three runs, and the process's resident memory after it. The load reads the graph's tables of
  evidence with it and makes their indexes (:py:class:`idtrack.TheGraph`); nothing graph-wide is computed later.
  Loading needs no network and no table; the first load of a file on a machine reads it from disk and takes longer.
* **Conversions**: one call of :py:meth:`idtrack.API.convert` per string of a fixed, seeded sample of the graph's own
  identifiers (up to 2,000 each of gene, transcript and translation ids, with or without version, and of names and
  other external ids, each read at a seeded release of its life and converted to the snapshot release, one in four to
  an external database; 8,000 strings for each organism above), in three runs in one process, the run of the median
  rate kept with its median, 99th percentile and slowest call; the three runs give the same answers. A name that
  Ensembl displays for thousands of genes takes seconds, and more than ten seconds for the largest families
  (:ref:`known-costs`).

What the default call costs (:ref:`the two questions <reading-two-questions>`). Without a release, a string is read as
at the target, and each other meaning of it that leads to another gene is converted once more for the reading listed
beside the answer (a meaning carried only by the answer's genes costs none): once at each release its other meanings
are read at, and only as far as the listing reads it (its genes, no path, notes or readings beside it). Measured on
human with :py:meth:`idtrack.API.convert_many`, the graph loaded first, each call in a process of its own:

.. list-table::
    :header-rows: 1
    :widths: 50 25 25

    * - Batch
      - A release given (``from_release``: 116; for the annotation's names, 93)
      - The default call (no release)
    * - 30,000 identifiers: 20,000 gene ids and 10,000 names shaped like symbols, a seeded sample of the graph's own
        identifiers
      - |perf_batch_ids_given_s| (|perf_batch_ids_given_rate| a second), peak |perf_batch_ids_given_peak|
      - |perf_batch_ids_default_s| (|perf_batch_ids_default_rate| a second), peak |perf_batch_ids_default_peak|
    * - 20,000 distinct gene names of public mutation tables (the names the benchmark repository's experiment
        ``crossmodal`` reads from them)
      - |perf_batch_names_given_s| (|perf_batch_names_given_rate| a second), peak |perf_batch_names_given_peak|
      - |perf_batch_names_default_s| (|perf_batch_names_default_rate| a second), peak |perf_batch_names_default_peak|
    * - The |perf_batch_annotation_items| distinct gene names of Ensembl's annotation of release
        |perf_batch_annotation_release|, each gene's display name there as the graph records it: the features of a
        matrix made with that annotation, converted to release 116
      - |perf_batch_annotation_given_s| (|perf_batch_annotation_given_rate| a second), peak
        |perf_batch_annotation_given_peak|
      - |perf_batch_annotation_default_s| (|perf_batch_annotation_default_rate| a second), peak
        |perf_batch_annotation_default_peak|
    * - The name of every gene of the same annotation, |perf_batch_annotation_copies_items| names, the names of
        several genes made unique by a suffix as a matrix's features are (``RF00019``, ``RF00019-1``, ...):
        |perf_batch_annotation_copies_copies| of them copies
      - |perf_batch_annotation_copies_given_s| (|perf_batch_annotation_copies_given_rate| a second), peak
        |perf_batch_annotation_copies_given_peak|
      - |perf_batch_annotation_copies_default_s| (|perf_batch_annotation_copies_default_rate| a second), peak
        |perf_batch_annotation_copies_default_peak|

Names cost more than gene ids in the default call because a name's meanings are read from every database that files
it, and a name that has named several genes is converted once more for each of them. The answer's change and notes
are written a second time once its other meanings are listed. The annotation's names are converted faster, name for
name, than the mutation tables' names: each is the display name of a gene at the release it is read at, and most of
them name one gene, whose history from that release to 116 is followed once. Its few slow calls are names that
Ensembl displays for very many genes, such as the families of Rfam (:ref:`known-costs`): the calls that take a second
or more, |perf_batch_annotation_given_slow| with the release given and |perf_batch_annotation_default_slow| in the
default call, take |perf_batch_annotation_given_slow_share| and |perf_batch_annotation_default_slow_share| of the
batch's time.

The names made unique cost more than the distinct names for their copies, not their answers: a copy is answered as
the item it copies, and its notes are written for it again. With the release given, the conversions take
|perf_batch_annotation_copies_given_answers_s| and the notes of the copies
|perf_batch_annotation_copies_given_copies_s| (|perf_batch_annotation_copies_default_copies_s| in the default call),
|perf_batch_annotation_copies_given_top_share| of them for the |perf_batch_annotation_copies_given_top_copies| copies
of |perf_batch_annotation_copies_given_top|, a name that hundreds of genes share. The notes of a tie take time that
grows with its size: the names that name the most genes at release |perf_ties_release|, each with
|perf_ties_copies| copies, then the first alone and with a copy for each of its other genes, each call in a process
of its own (:ref:`known-costs`):

.. _time-and-memory-ties:

.. csv-table::
    :file: performance/ties.csv
    :header-rows: 1

For |perf_ties_per_gene_of| names a copy costs about |perf_ties_per_gene| for each gene of its tie (the last column).

.. _time-and-memory-range:

A list read at a range of releases (:ref:`dating-at-a-range`) is converted at every release of the range: measured on
human with :py:meth:`idtrack.API.convert_many`, the first |perf_range_items| identifiers of the batch of 30,000 above,
read at ranges that end at release 116, each call in a process of its own:

.. csv-table::
    :file: performance/range.csv
    :header-rows: 1

The cost follows the width of the range times the list: from five releases on, each identifier and release costs
about as much (the last column, a little less than a reading at one release), so a range of |perf_range_widest|
releases takes |perf_range_growth| times as long as one release, and the peak memory stays that of one release. A list
whose release is known is given that release (``from_release=<release>``); a range is for a list that cannot be dated
more narrowly (:ref:`known-costs`).

Each search has a budget of search states, the steps of its own work (:py:class:`idtrack.settings.SearchSettings`:
10,000,000 by default, and no limit of time, so that no conversion reads the clock and a result does not depend on the
machine; ``API.load(path, search=SearchSettings(...))`` sets other defaults for an API, and ``budget_states=`` of
:py:meth:`idtrack.API.convert` bounds one call, ``budget_seconds=`` adds a limit of time to it). A search of the
answer past its budget raises :py:class:`idtrack.errors.SearchBudgetExceededError`; no conversion of the measures
came near it, and :ref:`limitation-budget` gives the searches that do and what they cost. Threads share a loaded
graph but do not convert in parallel; a server scales with processes (:ref:`known-costs`).

The harmonizer (:doc:`harmonization`) converts every feature of every dataset in its constructor: on three public 10x
Genomics datasets of human blood cells (``pbmc3k`` of 2016, ``pbmc_1k_v3`` of 2018 and ``500_PBMC_3p_LT_Chromium_X``
of 2021: |perf_harmonize_features| features, read at their releases 75, 93 and 98 and converted to HGNC symbols), the
constructor takes |perf_harmonize_id_s| with the features read by id and |perf_harmonize_symbol_s| with them read by
symbol, merging the intersection (:py:meth:`idtrack.harmonize.HarmonizeFeatures.unify_multiple_anndatas`)
|perf_harmonize_merge_s|, and the process peaks at |perf_harmonize_peak|.


.. _time-and-memory-other-organisms:

The other organisms
-------------------

What building, loading and converting cost for the other organisms, snapshot release 116, the window from each
organism's first release and the shipped externals configurations, measured as above:

.. include:: performance/other.inc

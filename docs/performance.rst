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
  Ensembl displays for thousands of genes takes seconds (:ref:`known-costs`).

What the default call costs (:ref:`the two questions <reading-two-questions>`). Without a release, a string is read as
at the target, and each other meaning of it that leads to another gene is converted once more for the reading listed
beside the answer (a meaning carried only by the answer's genes costs none): once at each release its other meanings
are read at, and only as far as the listing reads it (its genes, no path, notes or readings beside it). Measured on
human with :py:meth:`idtrack.API.convert_many`, the graph loaded first, each call in a process of its own:

.. list-table::
    :header-rows: 1
    :widths: 50 25 25

    * - Batch
      - A release given (``from_release=116``)
      - The default call (no release)
    * - 30,000 identifiers: 20,000 gene ids and 10,000 names shaped like symbols, a seeded sample of the graph's
      - |perf_batch_ids_given_s| (|perf_batch_ids_given_rate| a second), peak |perf_batch_ids_given_peak|
      - |perf_batch_ids_default_s| (|perf_batch_ids_default_rate| a second), peak |perf_batch_ids_default_peak|
    * - 20,000 distinct gene names of public mutation tables (the names the benchmark repository's experiment
        ``crossmodal`` reads from them)
      - |perf_batch_names_given_s| (|perf_batch_names_given_rate| a second), peak |perf_batch_names_given_peak|
      - |perf_batch_names_default_s| (|perf_batch_names_default_rate| a second), peak |perf_batch_names_default_peak|

Names cost more than gene ids in the default call because a name's meanings are read from every database that files
it, and a name that has named several genes is converted once more for each of them.

Each conversion has a budget (:py:class:`idtrack.settings.SearchSettings`: 200,000 search states and 30 s by default;
``API.load(path, search=SearchSettings(...))`` sets other defaults for an API, and ``budget_states=`` /
``budget_seconds=`` of :py:meth:`idtrack.API.convert` bound one call); a search past it raises
:py:class:`idtrack.errors.SearchBudgetExceededError` (no conversion of the measures came near it). Threads share a
loaded graph but do not convert in parallel; a server scales with processes (:ref:`known-costs`).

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

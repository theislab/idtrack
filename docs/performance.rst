.. _time-and-memory:

===============
Time and Memory
===============

What building, fetching, loading and converting cost, for human, mouse, pig and the two macaques, snapshot release 115,
the window from each organism's first release and the shipped externals configurations; the other organisms are in
:ref:`time-and-memory-other-organisms`.
Other pages give ranges and point here; these tables are the one place that holds the numbers.

.. list-table::
    :header-rows: 1
    :widths: 28 14 14 14 14 16

    * -
      - Pig
      - Rhesus
      - Cynomolgus
      - Mouse
      - Human
    * - Build (tables on disk)
      - 13 to 27 min
      - 14 to 23 min
      - 8 to 11 min
      - 40 min to 1 h 46
      - 2 h 16 to 3 h 30
    * - Peak memory of the build
      - 1.8 to 3.4 GB
      - 1.7 to 3.3 GB
      - 1.1 to 1.7 GB
      - 4.6 to 10.4 GB
      - 6.8 to 16.0 GB
    * - Tables on disk
      - at most 1.1 GB
      - at most 1.3 GB
      - 0.24 GB
      - at most 3.2 GB
      - at most 9.1 GB
    * - Graph file
      - 51.5 MB
      - 43.1 MB
      - 27.8 MB
      - 131.9 MB
      - 204.7 MB
    * - Fetch from a mirror folder
      - 2.4 s
      - 2.1 s
      - 1.6 s
      - 5.8 s
      - 8.7 s
    * - Load of the graph file
      - 1.62 s
      - 1.42 s
      - 0.80 s
      - 4.55 s
      - 7.44 s
    * - Resident memory after the load
      - 0.52 GB
      - 0.42 GB
      - 0.31 GB
      - 1.30 GB
      - 1.99 GB
    * - Single conversions per second
      - 598
      - 236
      - 235
      - 346
      - 860
    * - Per conversion: median / 99th percentile
      - 0.63 / 8.1 ms
      - 0.52 / 6.3 ms
      - 0.55 / 3.9 ms
      - 0.66 / 30.1 ms
      - 0.65 / 5.7 ms
    * - Slowest conversion
      - 4.5 s
      - 25.9 s
      - 22.7 s
      - 0.74 s
      - 0.51 s

How each row was measured, with this version on a Linux server:

* **Build** and **peak memory**: builds of each graph from Ensembl's tables already in the local repository, one
  process each, on two machines; the range is theirs (a build that also computes the derived tables of every release
  takes the longer time). A first build also downloads the tables, which depends on the network: the cynomolgus graph
  took 12 to 14 minutes from nothing over HTTPS, the human graph about 3.5 hours plus the download. Run a long
  build where it may run for hours (a batch job, ``nohup``); an interrupted build starts again from the tables already
  downloaded.
* **Tables on disk**: a cynomolgus repository built from nothing holds 0.24 GB; for the others, the table folders of
  those builds, which also hold tables of other selections of databases, so these are upper bounds.
* **Graph file**: the files of the graphs of 115. Sizes vary a little from build to build (the cynomolgus graph file
  has been 22.5 to 24.1 MB).
* **Fetch**: ``idtrack fetch <organism> --from <folder>`` into an empty repository, the folder and the repository on a
  networked file system: the copy of the file, the load of the graph and the computation of its content digest (the
  check that accepts it), the median of three runs of the time the command reports. A download from the release's
  assets adds the transfer of the file's size, which depends on the network. The check alone peaks at 1.9 GB of
  memory for human.
* **Load** and **memory**: :py:meth:`idtrack.API.load` in a new process with the file in the operating system's cache,
  the lower median of three runs, and the process's resident memory after it. The load reads the graph's tables of
  evidence with it and makes their indexes (:py:class:`idtrack.TheGraph`); nothing graph-wide is computed later. ``import idtrack`` adds about 0.5 s (up
  to 16 s on a cold network file system); the first load of a file on a machine reads it from disk and takes longer.
  Loading needs no network and no table.
* **Conversions**: one call of :py:meth:`idtrack.API.convert` per distinct identifier of a fixed, seeded sample of
  7,468 to 8,051 strings per organism (gene, transcript and translation ids with and without version, symbols and
  other external ids of every release of the window, converted to a release of the graph and partly to an external
  database), Python 3.13, 4 cores, the lower median of three runs. The slowest calls of pig and the macaques are the
  case of :ref:`known-costs` of a name displayed for thousands of genes, avoidable as that section says; those of mouse
  and human take less than a second. :py:meth:`idtrack.API.convert_many` converts each distinct string of a batch
  once.

Each conversion has a budget (:py:class:`idtrack.settings.SearchSettings`: 200,000 search states and 30 s by default;
``API.load(path, search=SearchSettings(...))`` sets other defaults for an API, and ``budget_states=`` /
``budget_seconds=`` of :py:meth:`idtrack.API.convert` bound one call); a search past it raises
:py:class:`idtrack.errors.SearchBudgetExceededError` (no conversion of the measurements came near it). Threads share a
loaded graph but do not convert in parallel; a server scales with processes (:ref:`known-costs`).

The harmonizer (:doc:`harmonization`) converts every feature of every dataset in its constructor: on three test
datasets of 50 cells that hold every gene of the organism, 35 s (cynomolgus) to 199 s (human), at a peak of 0.8 to
2.9 GB; merging them (:py:meth:`idtrack.harmonize.HarmonizeFeatures.unify_multiple_anndatas`) 8 to 19 s.


.. _time-and-memory-other-organisms:

The other organisms
-------------------

What building, loading and converting cost for the other organisms, snapshot release 115, the window from each
organism's first release and the shipped externals configurations:

.. list-table::
    :header-rows: 1
    :widths: 23 11 11 11 11 11 11 11

    * -
      - Rat
      - Zebrafish
      - Marmoset
      - Chimpanzee
      - Gorilla
      - Rabbit
      - Mouse lemur
    * - Build (tables on disk)
      - 29 to 43 min
      - 33 to 48 min
      - 17 to 19 min
      - 28 to 40 min
      - 18 to 26 min
      - 12 to 15 min
      - 14 to 16 min
    * - Peak memory of the build
      - 4.9 GB
      - 5.8 GB
      - 2.8 GB
      - 3.7 GB
      - 2.4 GB
      - 1.9 GB
      - 2.1 GB
    * - Tables on disk
      - 0.88 GB
      - 0.95 GB
      - 0.58 GB
      - 0.79 GB
      - 0.63 GB
      - 0.44 GB
      - 0.48 GB
    * - Graph file
      - 71.0 MB
      - 74.0 MB
      - 50.9 MB
      - 43.9 MB
      - 29.4 MB
      - 27.1 MB
      - 27.2 MB
    * - Load of the graph file
      - 2.30 s
      - 2.37 s
      - 1.68 s
      - 1.13 s
      - 0.84 s
      - 0.80 s
      - 0.76 s
    * - Resident memory after the load
      - 0.68 GB
      - 0.77 GB
      - 0.46 GB
      - 0.45 GB
      - 0.31 GB
      - 0.29 GB
      - 0.30 GB
    * - Single conversions per second
      - 629
      - 414
      - 989
      - 686
      - 1,482
      - 1,091
      - 1,409
    * - Per conversion: median / 99th percentile
      - 0.77 / 11.9 ms
      - 0.87 / 16.2 ms
      - 0.66 / 5.3 ms
      - 0.74 / 8.5 ms
      - 0.54 / 2.6 ms
      - 0.59 / 2.7 ms
      - 0.55 / 3.1 ms
    * - Slowest conversion
      - 0.10 s
      - 0.56 s
      - 0.07 s
      - 0.18 s
      - 0.02 s
      - 0.09 s
      - 0.03 s

How each row was measured, with this version on a Linux server, one process each:

* **Build (tables on disk)**: builds from Ensembl's tables already in a local repository (every table the build
  reads was there; the tables it derives from them were computed again), on two machines; the range is theirs.
  **Peak memory**: the largest of the builds, a process of the build alone. A first build also downloads the tables it reads,
  which depends on the network: over HTTPS, that took 18 to 32 minutes for these organisms.
* **Tables on disk**: the table folders of the local repository after a build (Ensembl's tables and the tables
  derived from them). **Graph file**: the file of the graph of 115; every build gave the same content digest.
* **Load** and **memory**: :py:meth:`idtrack.API.load` in a new process with the file in the operating system's cache,
  the lower median of three runs, and the process's resident memory after it.
* **Conversions**: one call of :py:meth:`idtrack.API.convert` with its defaults per string of a fixed, seeded sample of
  1,000 distinct identifiers drawn from the graph itself (Ensembl gene, transcript and translation ids with and
  without version, ids and names of the external databases it holds; synonyms left out), in the process of the load
  measure, Python 3.13, the lower median of three runs. This sample is not the one of the five organisms above (drawn
  from the benchmarks' corpus of each, which the other organisms do not have), so the two tables' conversion rows
  are not comparable with each other.

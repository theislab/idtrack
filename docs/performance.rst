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
    * - First build (Ensembl's tables on disk)
      - 32 min
      - 33 min
      - 13 min
      - 1 h 46
      - 3 h 30
    * - Build with the derived tables stored
      - 9 min
      - 11 min
      - 3 min
      - 31 min
      - 52 min
    * - Peak memory of the build: first / with the derived tables stored
      - 3.4 / 3.3 GB
      - 3.3 / 3.2 GB
      - 1.7 / 1.7 GB
      - 10.4 / 10.0 GB
      - 16.0 / 15.3 GB
    * - Tables on disk
      - 1.17 GB
      - 1.33 GB
      - 0.41 GB
      - 3.23 GB
      - 9.69 GB
    * - Graph file
      - 51.5 MB
      - 43.1 MB
      - 27.8 MB
      - 131.9 MB
      - 204.7 MB
    * - The databases' own records: statements (nodes they add)
      - 198,526 (83,300)
      - 167,571 (67,543)
      - 97,019 (60,195)
      - 661,368 (328,702)
      - 628,806 (326,359)
    * - Their cut files; the graph file with them
      - 3.3 MB; 53.3 MB
      - 2.6 MB; 44.6 MB
      - 1.4 MB; 28.9 MB
      - 13.1 MB; 139.1 MB
      - 10.6 MB; 211.6 MB
    * - Fetch from a mirror folder
      - 2.4 s
      - 2.1 s
      - 1.6 s
      - 5.8 s
      - 8.7 s
    * - Load of the graph file
      - 1.30 s
      - 1.18 s
      - 0.75 s
      - 4.17 s
      - 7.50 s
    * - Resident memory after the load
      - 0.55 GB
      - 0.48 GB
      - 0.35 GB
      - 1.34 GB
      - 2.07 GB
    * - Single conversions per second
      - 794
      - 812
      - 878
      - 496
      - 383
    * - Per conversion: median / 99th percentile
      - 1.06 / 2.9 ms
      - 0.98 / 2.5 ms
      - 0.84 / 1.6 ms
      - 1.38 / 4.1 ms
      - 1.72 / 7.0 ms
    * - Slowest conversion
      - 0.05 s
      - 0.30 s
      - 1.03 s
      - 0.84 s
      - 2.58 s

How each row was measured, with this version on a Linux server:

* **Build** and **peak memory**: two builds of each graph, one process each on two cores. The **first build** finds
  Ensembl's tables it reads in the local repository and computes every table derived from them: among them the cross
  references of every release, read once into the rows of the links and the paired rows of a label and its record, and
  the filing of the databases. The **build with the derived tables stored** finds those tables as the first build left
  them and makes the graph and the tables of its evidence. A first build also downloads the tables it reads, which
  depends on the network. Run a long build where it may run for hours (a batch job, ``nohup``); an interrupted build
  starts again from the tables already downloaded or derived.
* **Tables on disk**: the table folders of the local repository after the first build: Ensembl's tables the build
  reads and the tables derived from them.
* **Graph file**: the files of the graphs of 115. Two builds give files whose sizes differ by a few bytes (the
  record holds the build's date) and the same content digest.
* **The databases' own records** (:ref:`graphs-sources`): the rows of the graph's table of statements and the nodes
  of the strings that only they name, from the files pinned in this version; their cut files are what a build reads
  (fetched once from the release's assets). The graph file with them is that of a first build of the same tables that
  holds them, and the rows above (build, load, memory) are measured without them. Reading the files and making the
  table add 2 to 19 s to a build (mouse lemur 1.9 s, human 14.7 s, mouse 19.0 s) and 2.6 to 5.5 % to the graph file
  (marmoset 2.6 %, human 3.4 %, mouse 5.5 %).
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
* **Conversions**: one call of :py:meth:`idtrack.API.convert` per string of a fixed, seeded sample of 8,000 distinct
  strings per organism (up to 2,000 each of gene, transcript and translation ids, with or without version, and of
  names and other external ids, each read at a seeded release of its life and converted to the snapshot, one in four
  to an external database), Python 3.13, 8 cores reserved, the run of the median rate of three. A name that Ensembl
  displays for thousands of genes takes seconds (:ref:`known-costs`). :py:meth:`idtrack.API.convert_many` converts each
  distinct string of a batch once.

What deciding an answer costs. Every conversion reads, for each gene read, the record, the content and the place at
the target release, and the records of other databases on the genes they name, and keeps their rows of evidence, so
that ``result.agreement``, the class and :py:meth:`idtrack.API.verify_evidence` rest on them; an answer that only
followed Ensembl's history would cost about two thirds. Of the time of a conversion, reading the content takes about
a fifth (carrying each transcript to the target release through its own recorded events and reading its holder there),
writing the notes about a sixth, walking the record and finding the release read and the genes it stands for about a
tenth each, the records of other databases, the paths of the candidates and the search through identifiers two genes
carried less than a tenth each, and the identical place, the nearest places and the parts a few percent each.

What the default reading costs (:ref:`the two questions <reading-two-questions>`). Without a release, a string is read
as at the target, and each other meaning of it that leads to another gene is converted once more for the reading
listed beside the answer (a meaning carried only by the answer's genes costs none): once at each release its other
meanings are read at, and only as far as the listing reads it (its genes, no path, notes or readings beside it).
Measured on human with :py:meth:`idtrack.API.convert_many`, the graph loaded first, each call in a process of its own,
the faster of two runs:

.. list-table::
    :header-rows: 1
    :widths: 50 25 25

    * - Batch
      - A release given (``from_release=115``)
      - The default call (no release)
    * - 30,000 identifiers: 20,000 gene ids and 10,000 symbols, a seeded sample of the graph's
      - 48.7 s (616 a second), peak 2.5 GB
      - 48.8 s (615 a second), peak 2.5 GB
    * - 20,000 distinct gene names of public mutation tables (each table's name column)
      - 47.0 s (426 a second), peak 2.5 GB
      - 68.2 s (293 a second), peak 2.5 GB

Names cost more than gene ids in the default reading because a name's meanings are read from every database that
files it, and a name that has named several genes is converted once more for each of them: of the default call on
these names, converting the other meanings takes about a quarter, and writing the answer's change and notes again
once its other meanings are listed about a twelfth.

Each conversion has a budget (:py:class:`idtrack.settings.SearchSettings`: 200,000 search states and 30 s by default;
``API.load(path, search=SearchSettings(...))`` sets other defaults for an API, and ``budget_states=`` /
``budget_seconds=`` of :py:meth:`idtrack.API.convert` bound one call); a search past it raises
:py:class:`idtrack.errors.SearchBudgetExceededError` (no conversion of the measurements came near it). Threads share a
loaded graph but do not convert in parallel; a server scales with processes (:ref:`known-costs`).

The harmonizer (:doc:`harmonization`) converts every feature of every dataset in its constructor: on three public 10x
Genomics datasets of human blood cells (``pbmc3k`` of 2016, ``pbmc_1k_v3`` of 2018 and ``500_PBMC_3p_LT_Chromium_X``
of 2021: 32,738, 33,538 and 36,601 features, read at their releases 75, 93 and 98 and converted to HGNC symbols), the
constructor takes 259 s with the features read by id and 324 s with them read by symbol, merging the intersection
(:py:meth:`idtrack.harmonize.HarmonizeFeatures.unify_multiple_anndatas`) 14 to 15 s, and the process holding both
harmonizers peaks at 4.4 GB.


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
    * - First build (Ensembl's tables on disk)
      - 43 min
      - 48 min
      - 18 min
      - 40 min
      - 26 min
      - 20 min
      - 21 min
    * - Build with the derived tables stored
      - 11 min
      - 12 min
      - 9 min
      - 9 min
      - 7 min
      - 6 min
      - 8 min
    * - Peak memory of the build: first / with the derived tables stored
      - 4.9 / 4.7 GB
      - 5.8 / 5.7 GB
      - 2.8 / 2.8 GB
      - 3.7 / 3.5 GB
      - 2.4 / 2.2 GB
      - 1.9 / 1.9 GB
      - 2.1 / 2.1 GB
    * - Tables on disk
      - 1.08 GB
      - 1.21 GB
      - 0.69 GB
      - 0.95 GB
      - 0.71 GB
      - 0.51 GB
      - 0.56 GB
    * - Graph file
      - 71.0 MB
      - 74.0 MB
      - 50.9 MB
      - 43.9 MB
      - 29.4 MB
      - 27.1 MB
      - 27.2 MB
    * - The databases' own records: statements (nodes they add)
      - 228,075 (154,376)
      - 270,524 (165,388)
      - 125,799 (68,892)
      - 185,707 (79,039)
      - 67,303 (55,539)
      - 85,192 (67,667)
      - 64,806 (55,030)
    * - Their cut files; the graph file with them
      - 4.0 MB; 73.9 MB
      - 3.6 MB; 77.2 MB
      - 1.5 MB; 52.2 MB
      - 3.5 MB; 45.6 MB
      - 1.8 MB; 30.4 MB
      - 1.4 MB; 28.3 MB
      - 1.1 MB; 28.2 MB
    * - Load of the graph file
      - 1.86 s
      - 2.27 s
      - 1.36 s
      - 1.30 s
      - 1.02 s
      - 0.99 s
      - 0.86 s
    * - Resident memory after the load
      - 0.71 GB
      - 0.81 GB
      - 0.50 GB
      - 0.50 GB
      - 0.35 GB
      - 0.33 GB
      - 0.33 GB
    * - Single conversions per second
      - 499
      - 175
      - 728
      - 674
      - 948
      - 797
      - 969
    * - Per conversion: median / 99th percentile
      - 1.19 / 10.0 ms
      - 1.34 / 197.5 ms
      - 1.08 / 4.6 ms
      - 1.07 / 6.4 ms
      - 0.94 / 3.3 ms
      - 0.98 / 3.6 ms
      - 0.92 / 2.9 ms
    * - Slowest conversion
      - 0.13 s
      - 0.52 s
      - 0.08 s
      - 0.13 s
      - 0.03 s
      - 0.09 s
      - 0.04 s

How each row was measured, with this version on a Linux server, one process each:

* **Build** and **peak memory**: the first build and the build with the derived tables stored, as for the five
  organisms above.
* **Tables on disk**: the table folders of the local repository after the first build (Ensembl's tables the build
  reads and the tables derived from them). **Graph file**: the file of the graph of 115; both builds gave the same
  content digest.
* **Load** and **memory**: :py:meth:`idtrack.API.load` in a new process with the file in the operating system's cache,
  the lower median of three runs, and the process's resident memory after it.
* **The databases' own records**: as for the five organisms above.
* **Conversions**: one call of :py:meth:`idtrack.API.convert` with its defaults per string of a fixed, seeded sample of
  1,000 distinct identifiers drawn from the graph itself (Ensembl gene, transcript and translation ids with and
  without version, ids and names of the external databases it holds; synonyms left out), in the process of the load
  measure, Python 3.13, the lower median of three runs. This sample is not the one of the five organisms above
  (each string read at a release of its life, partly to an external database), so the two tables' conversion rows
  are not comparable with each other.

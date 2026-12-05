.. _cli:

============
Command Line
============

``idtrack`` (or ``python -m idtrack``) fetches, builds, checks and describes graphs, converts identifiers and files of
them, harmonizes ``.h5ad`` datasets, joins two gene lists with a report, writes what became of a whole release's gene
ids, maps a dataset onto a model's vocabulary and dates Ensembl's releases, without writing Python. Each command is a
thin layer over the API and gives its answers. ``idtrack --help`` and ``idtrack <command> --help`` print the options
below; ``idtrack --version`` the version.


A first session
---------------

The commands print what follows (the last one the provenance of its table, then one row per identifier); the outputs
on this page are written by running them on the graphs of Ensembl 116:

.. literalinclude:: examples/cli/01_first_session.out
    :language: console

Every command that takes a graph takes its **name**: a file, an organism (``human``, ``cynomolgus``),
``<organism>@<release>`` or the start of its content digest, resolved in the repository (``-r``; else the
environment variable ``IDTRACK_REPOSITORY``; else ``idtrack_cache``) without the network (:doc:`graphs`). The size of
each organism's graph file is on :doc:`performance`.


``idtrack fetch``
-----------------

.. literalinclude:: examples/cli/00_usage_fetch.out
    :language: console

Fetches a released graph of this version's catalogue into the repository (made if missing): ``human`` (the newest
snapshot listed), ``human@116``, ``--digest`` (12 or more characters of the content digest) or ``--all``. The file is
downloaded under a temporary name, its content digest is computed and, only when it is the catalogue's, the file takes
its name; a graph the repository holds already is checked and kept, and a file of another graph under the released
graph's name is never replaced. ``--from`` fetches from a mirror (a folder, or the address of a folder of graph files)
instead of the release's assets. It prints, per graph, the file, its size, where it came from (``already in the
repository``, or the address and whether the bytes are those of the published file) and the time, then
``content digest: ok (<digest>)``. :doc:`graphs` says what a released graph is and how its digest is checked.


``idtrack graphs``
------------------

.. literalinclude:: examples/cli/00_usage_graphs.out
    :language: console

Lists the released graphs of this version's catalogue and the graph files of the repository, one tab-separated line
each: ``name``, ``releases``, ``format``, ``digest`` (its first 12 characters), ``size`` and ``state`` (``present``,
``absent``, ``other_graph``, ``not_readable``, ``not_listed``: :doc:`graphs`). It reads the files' records, not the
network. ``--json`` prints the list with full digests and paths.


``idtrack build``
-----------------

.. literalinclude:: examples/cli/00_usage_build.out
    :language: console

Builds the graph of an organism and a snapshot release from Ensembl's tables (:py:meth:`idtrack.API.build`), writes its
file into the repository, and prints the file's path and a line of what it holds. Tables already in the repository
are not downloaded again; if the repository holds the file of this graph, it is loaded and checked instead.

.. list-table::
    :widths: 32 68

    * - ``organism``
      - An organism of :doc:`organisms` (``homo_sapiens``, ``mus_musculus``, ``rattus_norvegicus``, ``danio_rerio``,
        ...) or its short name (``human``, ``mouse``, ``rat``, ``zebrafish``, ``pig``, ``rhesus``, ``cynomolgus``,
        ``marmoset``, ``chimpanzee``, ``gorilla``, ``rabbit``, ``"mouse lemur"``).
    * - ``snapshot_release``
      - The last Ensembl release of the graph (e.g. ``116``).
    * - ``-r``, ``--repository``
      - The folder of downloaded tables and graph files; made if missing (default: ``IDTRACK_REPOSITORY``, else
        ``idtrack_cache``).
    * - ``--first-release``
      - The first release of the graph (default: the organism's first release in IDTrack).
    * - ``--rebuild``
      - Build even if the graph file exists, and replace it.
    * - ``-q``, ``--quiet``
      - Log warnings and errors only (progress is logged to standard error).

A graph you build is named like a released one where the catalogue lists none of its organism and release
(``idtrack convert pig@110 ...`` after ``idtrack build pig 110``).


``idtrack verify``
------------------

.. literalinclude:: examples/cli/00_usage_verify.out
    :language: console

Checks a graph: that this version reads its format, that its record is valid for this version's organism table,
and that its content gives the digest the file records (seconds); for a graph this version lists, it also says so
(``released graph: homo_sapiens@116 of this version's catalogue``). With ``--tables`` (the folder of the tables it was
built from, the repository of ``idtrack build``; a table it lacks is downloaded), the self-tests of
:py:class:`idtrack.checks.GraphChecks` also compare the graph with its tables. With ``--results`` (a JSON file of ``idtrack convert --format json`` made on this graph), every row of
evidence of every conversion is found again in the graph's stored tables by the look-ups of its kind, and each answer
is computed again from its rows (:py:meth:`idtrack.API.verify_evidence`): the decision of each gene read the answer
rests on, by the engine's pure rules over the rows (the answer's genes and ``decided_by``), the relation of the
assemblies, the agreement, the fork and the class, and that a contested answer carries the note ``contested``. Not
checked again, because no row holds it: which genes read lead where a string is read as several genes, the candidates
beside the answer, the genes set apart as copies, the targets in the database asked for and the other notes'
sentences. A result whose row or field is not found again is printed with
what is not, and a file made on another graph (its provenance's digest) is not
checked. It prints one line per check and ``verified`` or ``NOT verified``; the exit status is 0 when everything holds
and 1 otherwise.

.. literalinclude:: examples/cli/04_verify.out
    :language: console


``idtrack info``
----------------

.. literalinclude:: examples/cli/00_usage_info.out
    :language: console

Shows what a graph holds (:py:meth:`idtrack.API.describe`): organism, releases, primary assembly, the assemblies
with the releases they serve, the external and final databases, the IDTrack version and commit that built it, and its
content digest. ``--json`` prints the description as JSON. The line of releases names the month Ensembl published the
first and the last (:doc:`releases`); the first session above shows it.


``idtrack convert``
-------------------

.. literalinclude:: examples/cli/00_usage_convert.out
    :language: console

Converts identifiers, of the command line and of a file (:py:meth:`idtrack.API.convert_many`; no network), to the
graph's snapshot release unless ``--to-release`` says otherwise, and writes a table (:ref:`cli-outputs`).

.. list-table::
    :widths: 32 68

    * - ``identifiers``
      - The identifiers, on the command line.
    * - ``-f``, ``--file``
      - A file of identifiers (``-`` for standard input), read by its form (:ref:`cli-files`).
    * - ``--column``
      - The column of the file to convert: its header's name or its number from 1.
    * - ``--from-release``
      - The release the identifiers are read at (``from_release``; default: :ref:`reading-starting-release`), a range
        of releases (``74-75``), or ``infer``: the list is dated first, its ids and its names apart, and read at its
        range (:doc:`dating`). The options of the table's provenance name the range read (``read_at``) and the dating.
    * - ``--from-year``
      - The year (``2014``) or month (``2014-06``) the list was written, as the reading time: the list is dated, its
        range cut to the releases in use then (:py:func:`idtrack.releases.in_use`), and read there; a list that fits
        none of them is read at the releases in use, and standard error says so. With ``--from-release``, only
        ``infer``.
    * - ``--to-release``
      - The target release (default: the graph's snapshot release).
    * - ``--to-database``
      - The database of the targets, e.g. ``"HGNC Symbol"`` (default: Ensembl gene ids; :ref:`database-names`).
    * - ``--from-database``
      - The external database the identifiers are ids of.
    * - ``--all``
      - Write every candidate's gene and target, in rank order, not only the best answer's (``view("all")``); the
        provenance's options say ``"strategy": "all"``.
    * - ``--no-inference``
      - Follow Ensembl's record only, without IDTrack's inferred links (``inference=False``).
    * - ``--format``
      - ``tsv`` (default), ``json`` (every result whole) or ``xlsx`` (needs ``--out``).
    * - ``-o``, ``--out``
      - The file to write (default: standard output).
    * - ``--explain``
      - Add every candidate's path (``explain=True``) to the JSON output (with ``--format json``).
    * - ``--min-found``
      - The share of the distinct identifiers that must be found (default 0.5); below it the exit status is 3.
    * - ``--fail-on-tie``
      - Exit with status 4 when a row is a tie.
    * - ``--max-unresolved``
      - Exit with status 4 when more rows than this are ``unresolved``.

An identifier that cannot be converted is a row with its status (:ref:`concept-statuses`), never an error of the
command. To another database: the genes of cynomolgus's newest assembly carry few VGNC or HGNC symbols, so
``--to-database "VGNC Symbol"`` answers these three ``no_target`` (``target`` empty, ``gene`` the gene), while
UniProt's gene names they do carry (the comment lines of the provenance left out):

.. literalinclude:: examples/cli/02_to_database.out
    :language: console


.. _cli-files:

Reading a file
^^^^^^^^^^^^^^

``-f`` reads a file as :py:func:`idtrack.read_gene_list` reads it (:ref:`dating-reading-a-file`), each rule a rule of
the file's form: gzip by its first bytes; a 10x feature file (its ids converted, its names kept beside them, the rows
of another feature type than ``Gene Expression`` set apart, counted on standard error and not converted), a matrix
folder, a 10x ``.h5``, an AnnData file's ``var``, a GEO series matrix, a GMT file, a delimited table with or without a
header (the column of Ensembl ids, else the column of names; ``--column`` chooses another, by its header or its
number from 1), or one identifier per line; a line that holds a delimiter is never one identifier. ``-`` reads
standard input as a text file.

The 10x feature file of a public dataset (``filtered_feature_bc_matrix/features.tsv.gz`` of 10x Genomics' 1k PBMCs
of 2018, ``pbmc_1k_v3``: :doc:`dating` gives its address), to HGNC symbols, and its rows counted by status:

.. literalinclude:: examples/cli/03_file.out
    :language: console


.. _cli-outputs:

Outputs
^^^^^^^

Every table starts with comment lines of its **provenance** (:py:class:`idtrack.results.Provenance`): ``# IDTrack``
and the version, ``# graph`` with the organism, the releases, the graph format and the content digest, ``# command``
with the command line, ``# options`` with the options that change an answer (JSON), and ``# written`` with the time
(UTC). Then a header line and one tab-separated row per identifier, with the standard columns
(:py:data:`idtrack.results.STANDARD_COLUMNS`):

.. list-table::
    :header-rows: 1
    :widths: 18 82

    * - Column
      - Holds
    * - ``query``
      - The identifier as given.
    * - ``read_as``, ``match``
      - The graph's identifier it was read as, and how it matched (:doc:`reading`).
    * - ``read_at``
      - The release it was read at.
    * - ``status``
      - What came back (:ref:`concept-statuses`).
    * - ``gene``
      - The answer's gene id with version; for a tie, the genes joined by ``;``; empty without an answer.
    * - ``target``
      - Its id in the database asked (``;``-joined for a tie); **empty** for ``no_target`` and without an answer: a
        gene id never stands in for a target.
    * - ``symbol``
      - The organism's name authority's symbol of the gene at the target release (HGNC for human, MGI for mouse,
        VGNC, then HGNC, for pig and the macaques; :py:data:`idtrack.organisms.SYMBOL_DATABASES`), the name the
        authority attaches to the gene itself there; empty where it gives none.
    * - ``route``, ``change``
      - What the answer rests on, and what became of the identifier (:doc:`glossary`); empty where the conversion
        does not state them.
    * - ``class``
      - The class of the answer (:py:func:`idtrack.results.class_of`: what decided it, how many independent origins
        agree, the assemblies, a fork); empty where the conversion does not state it.
    * - ``record_answer``
      - The genes Ensembl's gene record alone names at the target release, joined by ``;``; empty where the
        conversion does not state it.
    * - ``candidates``
      - The number of (gene, target) pairs the search reached.
    * - ``notes``, ``note``
      - The codes of the notes, joined by ``;``, and the sentence of the first warning (or of the first fact).

``--format json`` writes ``{"provenance": ..., "results": [...]}``, each result whole
(``ConversionResult.to_dict()``); ``--format xlsx`` a workbook whose sheet ``conversion`` holds
the standard columns as text cells (a spreadsheet does not turn ``MARCHF1`` or ``SEPTIN7`` into a date) and whose sheet
``provenance`` holds the provenance. From Python, :py:class:`idtrack.results.ConversionTable` has the same writers
(``to_tsv``, ``to_json``, ``to_xlsx``, ``to_frame``; :py:mod:`idtrack.output`, whose
:py:func:`~idtrack.output.read_tsv` and :py:func:`~idtrack.output.read_json` read the files back).


``idtrack harmonize``
---------------------

.. literalinclude:: examples/cli/00_usage_harmonize.out
    :language: console

Converts the features of each ``.h5ad`` dataset to the target release and merges the datasets into one ``.h5ad``
file (:py:class:`idtrack.harmonize.HarmonizeFeatures` and its
:py:meth:`~idtrack.harmonize.HarmonizeFeatures.unify_multiple_anndatas`; :doc:`harmonization`), with where each
feature was measured (``varm["idtrack_measured"]``) and the provenance (``uns["idtrack"]``). Each dataset is named
by its file's name without the extension and read by the harmonizer's default unless ``--from-release NAME=RELEASE``
(repeated; a release, a range ``74-75`` or ``infer``) or ``--from-year NAME=YEAR`` (a year or a month of writing)
names it; ``--merge`` and ``--features`` are the harmonizer's ``merge`` and ``features``;
``--take-transcript-holder`` and ``--take-nearest-successor`` are its two options of ties (both off by default:
:ref:`harmonization-ties`); ``--report`` writes the report (:py:meth:`~idtrack.harmonize.HarmonizeFeatures.report`)
as a tab-separated table after the provenance's comment lines, by counts too with ``--counts X`` or ``--counts
<layer>``; the conversions are cached per dataset in ``--cache`` (default: the folder ``harmonize`` in the
repository). It needs the ``harmonize`` extra (:doc:`installation`) and prints the file, the cells, the features and
the datasets.


``idtrack date``
----------------

.. literalinclude:: examples/cli/00_usage_date.out
    :language: console

Dates a list from its identifiers (:py:meth:`idtrack.API.date_list`; :doc:`dating`): the file is read as ``-f`` reads
it, and the command prints the provenance, how the file was read (``# list``), then one tab-separated line per field
of the dating (:py:data:`idtrack.dating.DATE_COLUMNS`); ``--format json`` prints ``{"provenance", "list", "dating"}``,
the dating being :py:class:`idtrack.results.ListDate`'s ``to_dict()``. Exit status 3 when nothing of the list is found
at any release. The 2016 10x feature file (``filtered_gene_bc_matrices/hg19/genes.tsv`` of 10x Genomics' ``pbmc3k``):

.. literalinclude:: examples/cli/05_date.out
    :language: console

The file's gene ids fit releases 74 and 75 alike, its names only 75: the list was written at 75. Read it there with
``idtrack convert human -f pbmc3k_genes.tsv --from-release infer``.


``idtrack join``
----------------

.. literalinclude:: examples/cli/00_usage_join.out
    :language: console

Joins two lists (:py:meth:`idtrack.API.join`; :doc:`joining`): each is read as ``-f`` reads a file (a 10x matrix folder
gives its counts), dated from its own identifiers unless ``--from-release-a``/``--from-release-b`` gives a release, a
range ``A-B`` or ``none``, and carried to ``--to-release``; ``--counts-a``/``--counts-b`` name a matrix folder whose
counts belong to a list read without them. The command prints the provenance, then the lists, the features per class
and list (and their counts), what each method of joining does, and the Methods sentence; ``--format json`` prints the
report's ``to_dict()`` (:py:meth:`idtrack.results.JoinReport.to_dict`: ``table``, ``summary``, ``top``, ``provenance``
and ``methods_sentence``). ``--table`` writes the table of every feature (TSV, or Parquet for a
name ending in ``.parquet``), ``--report`` the one-page report (HTML). Rows a list sets apart (10x features of another
type) are named on standard error and not joined.


``idtrack crosswalk``
---------------------

.. literalinclude:: examples/cli/00_usage_crosswalk.out
    :language: console

Writes what became of every gene id of ``from_release`` that is not active at ``to_release`` (every one with
``--all-ids``) at ``to_release`` (:py:meth:`idtrack.API.crosswalk`; :doc:`crosswalks`): the table, after the
provenance's comment lines, on standard output, or into ``--out`` (TSV, or Parquet for ``.parquet``), the file, its
rows and the gene ids per class then printed.


``idtrack vocab``
-----------------

.. literalinclude:: examples/cli/00_usage_vocab.out
    :language: console

Maps a dataset's features onto a vocabulary's tokens (:py:meth:`idtrack.API.map_to_vocabulary`; :doc:`vocabularies`):
both files are read as ``-f`` reads a file; the tokens are dated (or read at ``--vocabulary-release``) and carried to
the vocabulary's release, the features read at their own date (or ``--from-release``); several tokens go by ``--ties``.
The command prints the provenance, the features per class (with their counts where the features file is a matrix folder)
and the tokens measured; ``--out`` writes the table of every feature, ``--card`` the vocabulary's card as JSON
(:py:func:`idtrack.vocabulary.card_data`).


``idtrack releases``
--------------------

.. literalinclude:: examples/cli/00_usage_releases.out
    :language: console

Prints the month and the year Ensembl published each release (:py:mod:`idtrack.releases`; no network), one
tab-separated line each after a header line. Without a graph, every release of the table (``release``,
``published``); with one, the graph's releases and the assembly key that serves each (``release``, ``published``,
``assembly``), an empty ``published`` where the table states no date. ``--year`` prints the releases in use for a list
written in that year or month (:py:func:`idtrack.releases.in_use`), after a comment line that names them; with
``--json``, ``{"written", "in_use", "releases"}``.

.. literalinclude:: examples/cli/06_releases.out
    :language: console

``--json`` prints a JSON list: without a graph, the ``to_dict()`` of each release's
:py:class:`~idtrack.results.ReleaseDate`; with one, ``{"release", "date", "assembly"}`` per release of the graph,
``date`` the release's ``ReleaseDate.to_dict()`` or ``null``. What a date is, and where it comes from: :doc:`releases`.


.. _cli-exit-status:

Exit status
-----------

.. list-table::
    :header-rows: 1
    :widths: 10 90

    * - Status
      - Means
    * - 0
      - The command did its work (``convert``: whatever the statuses of the identifiers, above ``--min-found``).
    * - 1
      - An error of IDTrack (printed as one line, ``idtrack: error: <message>``, on standard error), or a check of
        ``verify`` that does not hold.
    * - 2
      - The command line cannot be parsed.
    * - 3
      - The input was read, but fewer of its distinct identifiers were found than ``--min-found`` asks (default half):
        the table is written, and the message on standard error says how many were found and how the file was read
        (a file read the wrong way finds almost nothing).
    * - 4
      - A condition set to stop a pipeline holds: a tie with ``--fail-on-tie``, more unresolved rows than
        ``--max-unresolved``.

``idtrack`` without a command prints its help.

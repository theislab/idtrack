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

.. code-block:: console

    $ idtrack fetch cynomolgus
    $ idtrack info cynomolgus
    $ idtrack convert cynomolgus TP53 BRCA1 MT-CO1 NOT_A_GENE

The last command prints the provenance of the table, then one row per identifier:

.. code-block:: text

    # IDTrack 0.2.0
    # graph macaca_fascicularis 91-115 format 6 digest 881d8af7db843120b8bdbb8c9c503089a449f5694dd321baf06c1233ebf9cccc
    # sources Ensembl 91-115; NCBI Gene 2026-12-01; UniProtKB 2026-11-04; VGNC 2026-11-29
    # command idtrack convert cynomolgus TP53 BRCA1 MT-CO1 NOT_A_GENE
    # options {"from_database": null, "from_release": null, "inference": true, "to_database": "ensembl_gene", "to_release": 115}
    # written 2026-11-30T20:03:29Z
    query	read_as	match	read_at	status	gene	target	symbol	route	change	class	record_answer	candidates	notes	note
    TP53	TP53	exact	115	converted	ENSMFAG00000038506.2	ENSMFAG00000038506.2			unchanged			1
    BRCA1	BRCA1	exact	115	converted	ENSMFAG00000043956.2	ENSMFAG00000043956.2			unchanged			1
    MT-CO1	MT-CO1	exact	114	converted	ENSMFAG00000060073.1	ENSMFAG00000060073.1			renamed			1	renamed	MT-CO1 named ENSMFAG00000060073.1 at 114; at 115 the gene no longer carries it and it is named COX1 there.
    NOT_A_GENE				not_found								0	not_in_graph	NOT_A_GENE is not an identifier of this graph at any release (91–115).

Every command that takes a graph takes its **name**: a file, an organism (``human``, ``cynomolgus``),
``<organism>@<release>`` or the start of its content digest, resolved in the repository (``-r``; else the
environment variable ``IDTRACK_REPOSITORY``; else ``idtrack_cache``) without the network (:doc:`graphs`). The
smallest graphs take about 27 MB (rabbit, mouse lemur, cynomolgus); human takes 204.7 MB (:doc:`performance`).


``idtrack fetch``
-----------------

.. code-block:: text

    idtrack fetch [--digest DIGEST] [--all] [--from SOURCE] [-r REPOSITORY] [graph]

Fetches a released graph of this version's catalogue into the repository (made if missing): ``human`` (the newest
snapshot listed), ``human@115``, ``--digest`` (12 or more characters of the content digest) or ``--all``. The file is
downloaded under a temporary name, its content digest is computed and, only when it is the catalogue's, the file takes
its name; a graph the repository holds already is checked and kept, and a file of another graph under the released
graph's name is never replaced. ``--from`` fetches from a mirror (a folder, or the address of a folder of graph files)
instead of the release's assets. It prints, per graph, the file, its size, where it came from (``already in the
repository``, or the address and whether the bytes are those of the published file) and the time, then
``content digest: ok (<digest>)``. :doc:`graphs` says what a released graph is and how its digest is checked.


``idtrack graphs``
------------------

.. code-block:: text

    idtrack graphs [--json] [-r REPOSITORY]

Lists the released graphs of this version's catalogue and the graph files of the repository, one tab-separated line
each: ``name``, ``releases``, ``format``, ``digest`` (its first 12 characters), ``size`` and ``state`` (``present``,
``absent``, ``other_graph``, ``not_readable``, ``not_listed``: :doc:`graphs`). It reads the files' records, not the
network. ``--json`` prints the list with full digests and paths.


``idtrack build``
-----------------

.. code-block:: text

    idtrack build [-r REPOSITORY] [--first-release FIRST_RELEASE] [--rebuild] [--authority-source AUTHORITY_SOURCE]
                  [--current-authorities] [-q] organism snapshot_release

Builds the graph of an organism and a snapshot release from Ensembl's tables (:py:meth:`idtrack.API.build`) and the
files of the databases' own records this version pins (:ref:`graphs-sources`), writes its file into the repository,
and prints the file's path and a line of what it holds. Tables already in the repository are not downloaded again;
if the repository holds the file of this graph, it is loaded and checked instead.

.. list-table::
    :widths: 32 68

    * - ``organism``
      - An organism of :doc:`organisms` (``homo_sapiens``, ``mus_musculus``, ``rattus_norvegicus``, ``danio_rerio``,
        ...) or its short name (``human``, ``mouse``, ``rat``, ``zebrafish``, ``pig``, ``rhesus``, ``cynomolgus``,
        ``marmoset``, ``chimpanzee``, ``gorilla``, ``rabbit``, ``"mouse lemur"``).
    * - ``snapshot_release``
      - The last Ensembl release of the graph (e.g. ``115``).
    * - ``-r``, ``--repository``
      - The folder of downloaded tables and graph files; made if missing (default: ``IDTRACK_REPOSITORY``, else
        ``idtrack_cache``).
    * - ``--first-release``
      - The first release of the graph (default: the organism's first release in IDTrack).
    * - ``--rebuild``
      - Build even if the graph file exists, and replace it.
    * - ``--authority-source``
      - A mirror of the cut files of the databases' own records (a folder, a ``file://`` address or the address of a
        folder); by default the addresses of the package's manifest. A file the repository's folder
        ``authority_sources`` holds is not fetched again; every file must have the manifest's sha256.
    * - ``--current-authorities``
      - Build from the databases' files as their sources serve them today (about 1.5 GB fetched into the repository)
        instead of the files this version pins: always a build, and of another graph, whose record names those files.
    * - ``-q``, ``--quiet``
      - Log warnings and errors only (progress is logged to standard error).

A graph you build is named like a released one where the catalogue lists none of its organism and release
(``idtrack convert pig@110 ...`` after ``idtrack build pig 110``).


``idtrack verify``
------------------

.. code-block:: text

    idtrack verify [--tables TABLES] [--results RESULTS] [-r REPOSITORY] graph

Checks a graph: that this version reads its format, that its record is valid for this version's organism table,
and that its content gives the digest the file records (seconds); for a graph this version lists, it also says so
(``released graph: homo_sapiens@115 of this version's catalogue``). With ``--tables`` (the folder of the tables it was
built from, the repository of ``idtrack build``; a table it lacks is downloaded), the self-tests of
:py:class:`idtrack.checks.GraphChecks` also compare the graph with its tables (cynomolgus under a minute, human about
8 minutes). With ``--results`` (a JSON file of ``idtrack convert --format json`` made on this graph), every row of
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

.. code-block:: text

    idtrack convert pig ENSSSCG00000025555 --from-release 67 --format json -o results.json
    idtrack verify pig --results results.json


``idtrack info``
----------------

.. code-block:: text

    idtrack info [--json] [-r REPOSITORY] graph

Shows what a graph holds (:py:meth:`idtrack.API.describe`): organism, releases, primary assembly, the assemblies
with the releases they serve, the external and final databases, the IDTrack version and commit that built it, its
content digest, the records it holds with their dates (``sources:``, as the provenance's line ``# sources``) and one
line per file of the databases' own records (``source file:``, with its source, date, address and sha256;
:ref:`graphs-sources`). ``--json`` prints the description as JSON. The line of releases names the month Ensembl published the
first and the last (:doc:`releases`):

.. code-block:: text

    organism: macaca_fascicularis
    releases: 91 (December 2017) to 115 (September 2025), snapshot 115


``idtrack convert``
-------------------

.. code-block:: text

    idtrack convert [-f FILE] [--column COLUMN] [--from-release FROM_RELEASE] [--from-year FROM_YEAR]
                    [--to-release TO_RELEASE] [--to-database TO_DATABASE] [--from-database FROM_DATABASE]
                    [--all] [--no-inference] [--format {tsv,json,xlsx}] [-o OUT] [--explain]
                    [--min-found MIN_FOUND] [--fail-on-tie] [--max-unresolved MAX_UNRESOLVED]
                    [-r REPOSITORY] graph [identifiers ...]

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
UniProt's gene names they do carry:

.. code-block:: console

    $ idtrack convert cynomolgus --to-database "UniProtKB Gene Name" TP53 BRCA1 MT-CO1

.. code-block:: text

    query	read_as	match	read_at	status	gene	target	symbol	route	change	class	record_answer	candidates	notes	note
    TP53	TP53	exact	115	converted	ENSMFAG00000038506.2	TP53			unchanged			1
    BRCA1	BRCA1	exact	115	converted	ENSMFAG00000043956.2	BRCA1			unchanged			1
    MT-CO1	MT-CO1	exact	114	converted	ENSMFAG00000060073.1	COX1			renamed			1	renamed	MT-CO1 named ENSMFAG00000060073.1 at 114; at 115 the gene no longer carries it and it is named COX1 there.

(the comment lines of the provenance come first; they are left out here).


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
of 2018), to HGNC symbols:

.. code-block:: console

    $ idtrack convert human -f features.tsv.gz --to-database "HGNC Symbol" -o pbmc1k.tsv
    $ grep -v '^#' pbmc1k.tsv | head -3

.. code-block:: text

    query	read_as	match	read_at	status	gene	target	symbol	route	change	class	record_answer	candidates	notes	note
    ENSG00000243485	ENSG00000243485	exact	115	converted	ENSG00000243485.6	MIR1302-2HG	MIR1302-2HG		unchanged			1
    ENSG00000237613	ENSG00000237613	exact	115	converted	ENSG00000237613.3	FAM138A	FAM138A		unchanged			1

Its 33,538 rows are 25,816 ``converted``, 7,521 ``no_target`` (genes without an HGNC symbol at 115), 197
``unresolved`` and 4 ``tie``.


.. _cli-outputs:

Outputs
^^^^^^^

Every table starts with comment lines of its **provenance** (:py:class:`idtrack.results.Provenance`): ``# IDTrack``
and the version, ``# graph`` with the organism, the releases, the graph format and the content digest, ``# sources``
with the records the graph holds and their dates (Ensembl's releases, then each database whose own records it holds
with the date of its latest file: :ref:`graphs-sources`), ``# command`` with the command line, ``# options`` with the options that change an answer (JSON), and ``# written`` with the time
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

.. code-block:: text

    idtrack harmonize --out OUT [--to-release TO_RELEASE] [--to-database TO_DATABASE]
                      [--from-release NAME=RELEASE] [--from-year NAME=YEAR] [--merge {flag,sum}]
                      [--features {union,intersect}] [--take-transcript-holder] [--take-nearest-successor]
                      [--report REPORT] [--counts COUNTS] [--cache CACHE] [-r REPOSITORY] graph inputs [inputs ...]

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

.. code-block:: text

    idtrack date [--column COLUMN] [--format {text,json}] [-r REPOSITORY] graph file

Dates a list from its identifiers (:py:meth:`idtrack.API.date_list`; :doc:`dating`): the file is read as ``-f`` reads
it, and the command prints the provenance, how the file was read (``# list``), then one tab-separated line per field
of the dating (:py:data:`idtrack.dating.DATE_COLUMNS`); ``--format json`` prints ``{"provenance", "list", "dating"}``,
the dating being :py:class:`idtrack.results.ListDate`'s ``to_dict()``. Exit status 3 when nothing of the list is found
at any release. The 2016 10x feature file (``filtered_gene_bc_matrices/hg19/genes.tsv`` of 10x Genomics' pbmc3k):

.. code-block:: console

    $ idtrack date human genes.tsv

.. code-block:: text

    # IDTrack 0.2.0
    # graph homo_sapiens 48-115 format 6 digest f922779314f8a27dd1d1a7a4f24e7b6a316fa7fb8f7b071f3d66857095682cfb
    # sources Ensembl 48-115; HGNC 2026-11-19; NCBI Gene 2026-12-01; UniProtKB 2026-11-04
    # command idtrack date human genes.tsv
    # options {"dating": "written at Ensembl 75 (February 2014), GRCh37; by its gene ids and symbols, 65378 of 65381 identifiers found"}
    # written 2026-11-30T23:42:06Z
    # list genes.tsv; tab, 2 columns, no header; a 10x feature file; Ensembl ids in column '1' (32738 of 32738); names in column '2' (32643 distinct)
    field	value
    range	75
    assembly	GRCh37
    datable	yes
    years	2014-2014
    rests_on	gene ids and symbols
    found	65378
    distinct	65381
    margin	155
    next_best	74
    gene ids	74 and 75 (32738 found, 0 not found)
    symbols	75 (32643 found, 0 not found)
    changes_if_read_today
    differ_within_range
    sentence	written at Ensembl 75 (February 2014), GRCh37; by its gene ids and symbols, 65378 of 65381 identifiers found

The file's gene ids fit releases 74 and 75 alike, its names only 75: the list was written at 75. Read it there with
``idtrack convert human -f genes.tsv --from-release infer``.


``idtrack join``
----------------

.. code-block:: text

    idtrack join [--to-release TO_RELEASE] [--to-database TO_DATABASE] [--from-release-a FROM_RELEASE_A]
                 [--from-release-b FROM_RELEASE_B] [--counts-a COUNTS_A] [--counts-b COUNTS_B] [--table TABLE]
                 [--report REPORT] [--format {text,json}] [-r REPOSITORY] graph a b

Joins two lists (:py:meth:`idtrack.API.join`; :doc:`joining`): each is read as ``-f`` reads a file (a 10x matrix folder
gives its counts), dated from its own identifiers unless ``--from-release-a``/``--from-release-b`` gives a release, a
range ``A-B`` or ``none``, and carried to ``--to-release``; ``--counts-a``/``--counts-b`` name a matrix folder whose
counts belong to a list read without them. The command prints the provenance, then the lists, the features per class
and list (and their counts), what each method of joining does, and the Methods sentence; ``--format json`` prints
``{"provenance", "summary", "methods_sentence"}``. ``--table`` writes the table of every feature (TSV, or Parquet for a
name ending in ``.parquet``), ``--report`` the one-page report (HTML). Rows a list sets apart (10x features of another
type) are named on standard error and not joined.


``idtrack crosswalk``
---------------------

.. code-block:: text

    idtrack crosswalk [--all-ids] [--out OUT] [-r REPOSITORY] graph from_release to_release

Writes what became of every gene id of ``from_release`` that is not active at ``to_release`` (every one with
``--all-ids``) at ``to_release`` (:py:meth:`idtrack.API.crosswalk`; :doc:`crosswalks`): the table, after the
provenance's comment lines, on standard output, or into ``--out`` (TSV, or Parquet for ``.parquet``), the file, its
rows and the gene ids per class then printed.


``idtrack vocab``
-----------------

.. code-block:: text

    idtrack vocab [--from-release FROM_RELEASE] [--vocabulary-release VOCABULARY_RELEASE] [--ties {none,split,each}]
                  [--out OUT] [--card CARD] [-r REPOSITORY] graph features vocabulary

Maps a dataset's features onto a vocabulary's tokens (:py:meth:`idtrack.API.map_to_vocabulary`; :doc:`vocabularies`):
both files are read as ``-f`` reads a file; the tokens are dated (or read at ``--vocabulary-release``) and carried to
the vocabulary's release, the features read at their own date (or ``--from-release``); several tokens go by ``--ties``.
The command prints the provenance, the features per class (with their counts where the features file is a matrix folder)
and the tokens measured; ``--out`` writes the table of every feature, ``--card`` the vocabulary's card as JSON
(:py:func:`idtrack.vocabulary.card_data`).


``idtrack releases``
--------------------

.. code-block:: text

    idtrack releases [--year YEAR] [--json] [-r REPOSITORY] [graph]

Prints the month and the year Ensembl published each release (:py:mod:`idtrack.releases`; no network), one
tab-separated line each after a header line. Without a graph, every release of the table (``release``,
``published``); with one, the graph's releases and the assembly key that serves each (``release``, ``published``,
``assembly``), an empty ``published`` where the table states no date. ``--year`` prints the releases in use for a list
written in that year or month (:py:func:`idtrack.releases.in_use`), after a comment line that names them; with
``--json``, ``{"written", "in_use", "releases"}``.

.. code-block:: console

    $ idtrack releases --year 2014 | head -4

.. code-block:: text

    # releases in use for a list written in 2014: 57-78 (published from 4 years before it to its end)
    release	published
    57	March 2010
    58	May 2010

.. code-block:: console

    $ idtrack releases | grep 2012

.. code-block:: text

    66	February 2012
    67	May 2012
    68	July 2012
    69	October 2012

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
      - An error of IDTrack (printed as one line, ``idtrack: error: <message>``, on standard error), a check of
        ``verify`` that does not hold, or a command or option this version does not offer yet.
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

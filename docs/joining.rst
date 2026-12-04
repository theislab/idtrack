.. _joining:

=========================
Joining Two Gene Lists
=========================

Two gene lists written at different releases (the features of two count matrices, a table of a paper and a model's
vocabulary) are joined by a reader in one of a few ways: by gene id, by symbol, or by gene id and then by symbol. Each
loses genes whose ids or names changed between the releases, and joining by symbol puts two different genes in one row
where a name moved. :py:meth:`idtrack.API.join` (``idtrack join`` on the command line) reads each list at its own
release, carries every feature to one target release through the identifier history, and joins two features where
their answers share a gene. Beside that join, it computes what each exact join does with every feature, by rules stated
on this page, so that the two can be compared row by row from the table alone.

A join adds columns and classes to conversions and never decides a gene: every row is the answer of
:py:meth:`idtrack.API.convert_many` (:doc:`concepts`).

The example below uses the released human graph of 115 (:doc:`installation`) and two public files of 10x Genomics: the
2016 dataset ``pbmc3k`` (``https://cf.10xgenomics.com/samples/cell-exp/1.1.0/pbmc3k/pbmc3k_filtered_gene_bc_matrices.tar.gz``,
unpacked into ``pbmc3k/``) and the 2021 dataset ``500_PBMC_3p_LT_Chromium_X``
(``https://cf.10xgenomics.com/samples/cell-exp/6.1.0/500_PBMC_3p_LT_Chromium_X/500_PBMC_3p_LT_Chromium_X_filtered_feature_bc_matrix.tar.gz``,
unpacked into ``pbmc500/``).


.. _joining-example:

The public pair
---------------

.. code-block:: console

    $ idtrack join human pbmc3k/filtered_gene_bc_matrices/hg19 pbmc500/filtered_feature_bc_matrix \
        --to-database "HGNC Symbol" --table join.tsv --report join.html

.. code-block:: text

    # IDTrack 0.2.0
    # graph homo_sapiens 48-115 format 7 digest 97663fd230269d95c19890b4c7a396d40cf382f5e2ee3e6366a300066c9a47a9
    # command idtrack join human pbmc3k/filtered_gene_bc_matrices/hg19 pbmc500/filtered_feature_bc_matrix --to-database 'HGNC Symbol' --table join.tsv --report join.html
    # options {"dating_a": "written at Ensembl 74 (December 2013) or 75 (February 2014), GRCh37; by its gene ids, 32738 of 32738 identifiers found", "dating_b": "written at Ensembl 98 (September 2019), GRCh38; by its gene ids, 36601 of 36601 identifiers found", "from_release_a": "infer", "from_release_b": "infer", "inference": true, "read_at_a": "74-75", "read_at_b": "98", "to_database": "HGNC Symbol", "to_release": 115}
    # written 2026-12-02T17:36:51Z
    A: hg19/ (a 10x matrix folder: genes.tsv; tab, 2 columns, no header; a 10x feature file; Ensembl ids in column '1' (32738 of 32738); names in column '2' (32643 distinct); counts of matrix.mtx): 32738 features, read at 74-75
    B: filtered_feature_bc_matrix/ (a 10x matrix folder: features.tsv.gz (gzip); tab, 3 columns, no header; a 10x feature file; Ensembl ids in column '1' (36601 of 36601); names in column '2' (36591 distinct); counts of matrix.mtx.gz): 36601 features, read at 98
    to: Ensembl 115
    class	A	B	counts A	counts B
    kept	28938	29128	6,280,125	6,366,133
    lost_by_id	703	5457	13,960	53,645
    lost_by_symbol	0	0	0	0
    restored	93	114	1,282	2,706
    another_gene_by_symbol	23	34	434	1,259
    merged_in_list	2008	1666	91,671	79,165
    tie	104	65	615	4,241
    unresolved	869	137	2,544	15,563
    not_found	0	0	0	0
    method	list	kept	lost	another_gene
    by_id	A	30358	2380	0
    by_id	B	30358	6243	0
    by_symbol	A	19980	12373	385
    by_symbol	B	19960	16311	330
    by_id_then_symbol	A	30641	2063	34
    by_id_then_symbol	B	30639	5927	35
    release_aware	A	30287	2451	0
    release_aware	B	30509	6092	0
    history	A	31122	1616	0
    history	B	30893	5708	0
    Methods: Gene lists were joined with IDTrack 0.2.0 (graph homo_sapiens 48-115, content digest 97663fd230269d95c19890b4c7a396d40cf382f5e2ee3e6366a300066c9a47a9): the first list (32738 features) was read at Ensembl 74 to 75 and the second (36601 features) at Ensembl 98, as their identifiers date them, and each feature was carried to Ensembl 115 through the identifier history; of the features with one gene, 67154 on the identifier itself or Ensembl's gene id history, 689 on Ensembl's record of the gene's transcripts and 321 on IDTrack's inference (the identical place, or an identifier two genes carried); 169 features were ties of several genes, 1006 had no gene at Ensembl 115, and 207 features that exact matching lost were joined through identifier history.

The first list was written at Ensembl 74 or 75 (GRCh37), the second at 98 (GRCh38); both are carried to 115. Joined
by gene id, 2,380 of the first list's features find no row; by gene id and then by symbol, 2,063 find none and 34 join
another gene; through identifier history, 1,616 have no partner, and none joins another gene. The numbers were measured
on a graph of human built by this version; the released graph has a digest of its own (:doc:`graphs`).

From Python, the same:

.. code-block:: python

    from idtrack import API, read_gene_list

    api = API.load(API.graph_path("homo_sapiens", 115, "./idtrack_cache"))
    a = read_gene_list("pbmc3k/filtered_gene_bc_matrices/hg19")       # a matrix folder: its features and counts
    b = read_gene_list("pbmc500/filtered_feature_bc_matrix")
    joined = api.join(a, b, to_database="HGNC Symbol")
    joined.to_html("join.html")
    joined.to_tsv("join.tsv")                                          # or "join.parquet"
    print(joined.methods_sentence())

A few rows of ``join.tsv`` (some columns), with what the methods do to them:

.. code-block:: text

    side  query            written_symbol  counts  gene                symbol     route              by_id  by_symbol     history  report_class
    a     ENSG00000161570  CCL5            5491    ENSG00000271503.7   CCL5       gene_record        lost   kept          kept     kept
    a     ENSG00000117289  TXNIP           4846    ENSG00000265972.7   TXNIP      transcript_record  lost   kept          kept     kept
    a     ENSG00000108294  PSMB3           1445    ENSG00000277791.6   PSMB3      inferred           lost   kept          kept     kept
    a     ENSG00000128534  NAA38           458     ENSG00000128534.9   LSM8       same_id            kept   another_gene  kept     kept
    b     ENSG00000183011  NAA38           631     ENSG00000183011.15  NAA38      same_id            kept   another_gene  kept     kept
    a     ENSG00000213240  NOTCH2NL        322     ENSG00000264343.8   NOTCH2NLA  transcript_record  lost   lost          kept     restored
    a     ENSG00000233276  GPX1            3471    ENSG00000233276.9   GPX1       same_id            lost   lost          lost     lost_by_id

CCL5's gene id of 2014 is no id of 2019: lost by gene id, joined by its symbol and through Ensembl's gene record.
NAA38 is joined by gene id, and by symbol to another gene: in the list of 2014, NAA38 names the gene named LSM8 at
115. NOTCH2NL
is joined only through history (the gene that holds its transcripts at 115). The second list holds no GPX1.


.. _joining-reading:

How each list is read
---------------------

Each list is read as IDTrack reads a list (:py:func:`idtrack.report.read_list`): dated from its own identifiers
(:doc:`dating`) and read at that range, every feature carried to the target release (``to_release``; by default the
graph's snapshot release). ``from_release_a`` and ``from_release_b`` (``--from-release-a``, ``--from-release-b``)
give a list's release or range instead, or ``None`` (``none``) to read each identifier where the graph holds it. A
list is anything :py:func:`idtrack.read_gene_list` reads: a file, a 10x matrix folder (whose counts come with it), a
table or a sequence of identifiers; ``counts_a`` and ``counts_b`` (``--counts-a``, ``--counts-b``: a matrix folder)
give the counts of a list read without them. ``to_database`` names the database of the column ``target`` and never
changes which features are joined: two features are joined by their genes.


.. _joining-methods:

The methods compared
--------------------

:py:data:`idtrack.results.JOIN_METHODS` names each method; :py:mod:`idtrack.join` computes each from the lists and
the answers alone:

.. list-table::
    :header-rows: 1
    :widths: 20 80

    * - Method
      - The features of the other list it joins a feature to
    * - ``by_id``
      - Those with the same gene id without its version (``ENSG00000141510.11`` and ``ENSG00000141510`` are one).
        Where both lists hold a column of gene ids.
    * - ``by_symbol``
      - Those with the same symbol (letter case kept). A symbol written as another symbol of its own list followed by
        ``-``, ``.`` or ``_`` and digits, that the graph holds as no name at any release, is compared without that
        suffix: a single-cell tool's suffix for a repeated name (``TBCE-1`` is ``TBCE``; ``IGHV3-30-2`` is a name of its
        own and stays). Where both lists hold names (a list of symbols alone, or a column of names beside the ids).
    * - ``by_id_then_symbol``
      - By gene id; a feature that this joins to nothing, by its symbol among the features of the other list whose gene
        ids are not in its own list.
    * - ``release_aware``
      - Those whose genes Ensembl's gene record alone gives at the target share one with this feature's: each list
        read at its own release and the gene record walked (the column ``record_answer``), the release-aware baseline.
    * - ``history``
      - Those whose answers share a gene with this feature's answer: the join through identifier history.

What a method does with a feature is one of :py:data:`idtrack.report.METHOD_OUTCOMES`, judged by IDTrack's reading
of both features: ``kept`` (joined to a feature of the same gene, or of one whose gene the reading cannot give),
``lost`` (joined to nothing) or ``another_gene`` (joined only to features that IDTrack's reading puts on other genes).
A method that does not apply leaves its column empty.


.. _joining-classes:

The classes
-----------

Each feature has one class of ``REPORT_CLASSES["join"]`` (:py:data:`idtrack.results.REPORT_CLASSES`), a function of
its conversion and of the outcomes above (:py:func:`idtrack.report.join_class`), decided in this order:

.. list-table::
    :header-rows: 1
    :widths: 22 40 38

    * - Class
      - When
      - The fields it reads
    * - ``not_found``
      - The string is no identifier of the graph at any release, or a version the graph does not hold.
      - ``status`` ``not_found`` or ``unknown_version``
    * - ``unresolved``
      - The identifier is in the graph, but no gene at the target release.
      - ``status`` ``unresolved``
    * - ``tie``
      - Several genes the evidence cannot rank (:doc:`concepts`): the join does not choose among them.
      - ``status`` ``tie``
    * - ``error``
      - Its conversion raised (a missing value, an exceeded budget).
      - ``status`` ``error``
    * - ``merged_in_list``
      - Another feature of the same list, with one gene, reaches one of its genes: one gene, several rows of one list.
      - ``gene`` of the list's features with ``status`` ``converted`` or ``no_target``
    * - ``another_gene_by_symbol``
      - Exact matching (by gene id, then by symbol) joins it only to features of other genes: joined to another gene.
      - ``by_id_then_symbol`` ``another_gene``
    * - ``kept``
      - Exact matching and identifier history both join it.
      - ``history`` ``kept``, ``by_id_then_symbol`` ``kept``
    * - ``restored``
      - Exact matching loses it; identifier history joins it, by its ``route``.
      - ``history`` ``kept``, ``by_id_then_symbol`` ``lost`` (or empty)
    * - ``lost_by_id``, ``lost_by_symbol``
      - No feature of the other list shares its gene: ``lost_by_id`` where both lists hold gene ids, else
        ``lost_by_symbol``.
      - ``history`` ``lost``

A feature that exact matching joins to another gene is ``another_gene_by_symbol`` whether or not identifier history
joins it, since a row of two genes is the harm the class counts. "Another gene" is IDTrack's reading, not a verdict:
what judges whether a name in a row named another gene is a record that IDTrack does not read for it, such as the naming
committees' dated records of which gene held a symbol when; the benchmark repository measures the reading against them,
and counts the names written in two lists under disjoint gene ids from the lists alone, with no tool (its experiment
``joins``).


.. _joining-table:

The table, the summary and the page
-----------------------------------

**The table** (``joined.table``, ``--table``): one row per feature of either list, in the lists' order: ``side`` (``a``
or ``b``), ``position`` in its list, ``written_symbol`` (the list's column of names, where it has one), the standard
columns of every conversion (:py:data:`idtrack.results.STANDARD_COLUMNS`, :doc:`cli`), then the columns of
:py:data:`idtrack.join.JOIN_COLUMNS`: ``exact_id`` and ``exact_symbol`` (the keys exact matching compares), ``partner``
(the features of the other list that share a gene), ``counts``, the outcome of each method, ``report_class`` and
``rests_on`` (what the answer rests on, in one line: :py:func:`idtrack.report.path_line`). The column ``class`` of the
standard columns is the class of the answer (:doc:`concepts`); the join's own class is ``report_class``. Written by
``joined.to_tsv(path)`` (:py:meth:`idtrack.results.JoinReport.to_tsv`) as TSV after the provenance's comment lines, or
as Parquet (``join.parquet``, the extra ``parquet``: ``pip install "idtrack[parquet]"``), and read back by
:py:func:`idtrack.report.read_table`.

**The summary** (``joined.summary``, JSON data): per list, how it was read (``sides``: the file, the features, the
release given, the range read at and the dating's sentence); the features per class (``classes``), per route of the
features with one gene (``routes``) and per route of the restored (``restored``), each also by counts where the list
gives them; what every method does (``methods``: kept, lost and another gene per list); and the genes each list reaches
and both share (``genes``). ``joined.top`` holds, per class, its five most counted features (or its first five,
without counts) with what each answer rests on.

**The page** (``joined.to_html(path)``: :py:meth:`idtrack.results.JoinReport.to_html`, ``--report``): one HTML file with
its style inline, no script and no address outside it, that holds the lists, the classes, the methods, the routes, the
most counted features of each class, the Methods sentence and the provenance.

**The Methods sentence** (``joined.methods_sentence()``: :py:meth:`idtrack.results.JoinReport.methods_sentence`): the
version, the graph and its content digest, how each list was read, the target release, the features per route, the ties,
the features without a gene and the features restored, filled with the call's own numbers.

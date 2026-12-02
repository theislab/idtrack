.. _dating:

=============================
Reading and Dating Gene Lists
=============================

A gene list (the features of a count matrix, a model's vocabulary, a table of a paper) was written at one release of
Ensembl, and it seldom says which. IDTrack reads the list from the file you have, without a graph, and then dates it
from its own identifiers: the releases at which the list is found alike. Read at that range, every identifier means
what it meant when the list was written, and where its meaning changed inside the range, the answer says so instead of
choosing.

The examples below use the released human graph of 115 (:doc:`installation`) and three public files of 10x Genomics:
the 2016 dataset ``pbmc3k`` (``https://cf.10xgenomics.com/samples/cell-exp/1.1.0/pbmc3k/pbmc3k_filtered_gene_bc_matrices.tar.gz``,
unpacked into ``pbmc3k/``) and the 2018 dataset ``pbmc_1k_v3``
(``https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_1k_v3/pbmc_1k_v3_filtered_feature_bc_matrix.tar.gz``, unpacked
into ``pbmc1k/``).


.. _dating-reading-a-file:

Reading a file
--------------

:py:func:`idtrack.read_gene_list` (:py:mod:`idtrack.lists`) reads a file, a folder or a table in memory and returns a
:py:class:`idtrack.results.GeneList`: the identifiers to convert, the column of Ensembl ids and the column of names
where the list has them, the kind of file, the rows kept apart, and, in ``source``, every decision the reading made.

.. code-block:: python

    from idtrack import API, read_gene_list

    api = API.load(API.graph_path("homo_sapiens", 115, "./idtrack_cache"))
    genes = read_gene_list("pbmc3k/filtered_gene_bc_matrices/hg19/genes.tsv")
    print(genes.kind, len(genes), genes.identifiers[0], genes.symbols[0])
    print(genes.source)
    features = read_gene_list("pbmc1k/filtered_feature_bc_matrix")
    print(features.kind, len(features), int(sum(features.counts)), features.set_apart)

.. code-block:: text

    10x_features 32738 ENSG00000243485 MIR1302-10
    genes.tsv; tab, 2 columns, no header; a 10x feature file; Ensembl ids in column '1' (32738 of 32738); names in column '2' (32643 distinct)
    matrix_folder 33538 9235144 ()

A line that holds a tab is never one identifier: its fields are the values, ids first and names beside them. A matrix
folder gives each feature its counts, summed over the cells of ``matrix.mtx(.gz)``.

**What is read** (:py:data:`idtrack.results.LIST_KINDS` names each kind):

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Form
      - How it is known, and what is read
    * - a 10x feature file (``genes.tsv``, ``features.tsv.gz``)
      - Tab-separated, two or three fields, no header, Ensembl ids first (or a third field of 10x's feature types):
        ids, then names. A reference of several genomes writes the genome before each id and name
        (``GRCh38_ENSG00000243485``): the prefix is removed.
        Rows whose type is not ``Gene Expression`` (antibody capture, CRISPR guides, multiplexing tags) are kept apart
        in ``set_apart`` with their type and are never read as genes.
    * - a 10x matrix folder
      - A folder with a feature file and ``matrix.mtx(.gz)``: the features, and each one's counts.
    * - a 10x HDF5 matrix (``.h5``)
      - ``matrix/features`` (``id``, ``name``, ``feature_type``) of Cell Ranger 3 and later, or a genome's ``genes`` and
        ``gene_names`` of Cell Ranger 2; the counts of each feature.
    * - an AnnData file (``.h5ad``)
      - Its ``var``: the index and the columns of text (categorical or not), read with h5py alone; the matrix is
        never read.
    * - a GEO series matrix
      - The row names of its table (between ``!series_matrix_table_begin`` and ``!series_matrix_table_end``).
    * - a GMT file of gene sets
      - The genes of every set, each once, in the order they first appear.
    * - a table (CSV, TSV, semicolons, R's ``write.table``), a plain list
      - The delimiter that splits the first lines alike; a header when its first line is not of its columns' form.
    * - a pandas DataFrame or Series, a list of strings
      - Their columns of text (a DataFrame's index too, unless a plain range of numbers).

**The rules**, each a rule of the file's form (:py:mod:`idtrack.lists` states them in full): a file is gzip-compressed
when it begins with gzip's bytes, whatever its name; a column holds Ensembl ids when more than nine tenths of its values
are Ensembl ids (:py:data:`idtrack.lists.ID_COLUMN_SHARE`), with or without a version, so that a few rows of another
form (a transgene, a spike-in) do not make it a column of names; the column of names is the other column of text with
the most distinct values. ``column=`` reads another column, by its header or by its position counted from 1;
``header=`` says whether the first line is a header where the rule cannot tell (a one-word title such as ``gene`` over a
column of names looks like a name). A spreadsheet is not read: save its sheet as CSV. A compressed HDF5 file
(``.h5ad.gz``) is not read in place: decompress it first.

What a list holds is read as written: a version stays (a versioned list dates more narrowly), and a spike-in, a
transgene or a mitochondrial gene is kept; what each is becomes plain when the list is dated or converted (an ERCC
spike-in is found at no release).


.. _dating-a-list:

Dating a list
-------------

:py:meth:`idtrack.API.date_list` dates a :py:class:`idtrack.results.GeneList` or a list of strings, and returns a
:py:class:`idtrack.results.ListDate`:

.. code-block:: python

    dated = api.date_list(genes)
    print(dated.range, dated.assembly, dated.datable, dated.years)
    print(dated.sentence)
    for kind, counted in dated.by_kind.items():
        print(f"{kind}: band {counted.band}, {counted.identifiers} found, {counted.not_found} not found")
    print(api.date_list(features).sentence)

.. code-block:: text

    75 GRCh37 True (2014, 2014)
    written at Ensembl 75 (February 2014), GRCh37; by its gene ids and symbols, 65378 of 65381 identifiers found
    gene ids: band (74, 75), 32738 found, 0 not found
    symbols: band (75,), 32643 found, 0 not found
    written at Ensembl 93 (July 2018), GRCh38; by its gene ids and symbols, 67052 of 67052 identifiers found

**The rule** (:py:mod:`idtrack.dating`):

1. **Each kind of identifier is counted apart**: Ensembl ids (of genes, transcripts and translations, with or without a
   version) and names (every other string; :py:data:`idtrack.dating.KINDS`). A string counts at a release, on the
   assembly that serves the release, where the graph reads it there as an identifier of that release: an Ensembl id at
   every release its node exists; a name where name resolution at that release reads it as a name, and never where it
   is only a synonym (a synonym says that the string was once a name or an alias, not that a table of that release
   wrote it). Each distinct identifier counts once.
2. **The band of a kind**: the best release is the one where most of its identifiers are found; another release is in
   the band unless the identifiers found at one of the two releases and not at the other make it significantly worse,
   by a one-sided sign test at the level :py:data:`idtrack.dating.SIGNIFICANCE` (0.05). A list of release R is found
   whole at R, and its neighbours lose only the few identifiers that changed between them; a difference of a few
   identifiers places nothing.
3. **The list's range**: the releases in the band of every kind, from the first to the last; where no release is in
   both, the band of the kind with more identifiers found, and the sentence says that the kinds disagree.
4. **Datable or not**: the list is datable when one assembly serves its range and the range spans at most
   :py:data:`idtrack.dating.DATABLE_YEARS` (3) years of Ensembl's publications. Otherwise the list cannot tell when it
   was written, and ``sentence`` says so, with the releases it fits alike.

Nothing is chosen within a range: the 2016 file's gene ids fit 74 and 75 alike, and its names only 75, so the list is
75; the 2018 file's ids fit 92 and 93, its names 93. ``margin`` is the count at the range's best release minus the
count at the best release outside it (``next_best``); ``found`` and ``distinct`` count the distinct identifiers of the
list (of its ids and its names together for a :py:class:`~idtrack.results.GeneList`) that are found at the range, and
in all. ``changes=True`` also counts what reading the list at its range changes: the identifiers whose answer differs
from the answer read without a release (``changes_if_read_today``) and those whose answers differ inside the range
(``differ_within_range``); it converts the list at every release of the range, and once without one.

**A list too short to date.** Five names that every release has fit every release; twelve old names fit the releases
at which they were names:

.. code-block:: python

    short = api.date_list(["TP53", "BRCA1", "EGFR", "KRAS", "MYC"])
    print(short.range, short.datable)
    print(short.sentence)
    old = ["MLL", "MLL2", "MLL3", "C10orf2", "FAM5B", "C11orf30", "C1orf186", "C9orf3", "SEPT9", "GPR98", "TP53", "BRCA1"]
    print(api.date_list(old).sentence)
    print(api.date_list(old, written=2012).sentence)

.. code-block:: text

    48-115 False
    cannot tell when it was written: its symbols fit every release from 48 (December 2007) to 115 (September 2025) alike (two assemblies); 5 of 5 identifiers found
    cannot tell when it was written: its symbols fit every release from 48 (December 2007) to 87 (December 2016) alike (two assemblies); 12 of 12 identifiers found
    cannot tell when it was written: its symbols fit every release from 49 (March 2008) to 69 (October 2012) alike (two assemblies); 12 of 12 identifiers found; cut to the releases in use for a list written in 2012

A list that is not datable still has its range: the releases it fits alike. Reading it there is honest (below): a name
that meant one gene over the whole range has one answer, and one that meant several is a tie of them.

**When the list was written.** ``written=`` (a year, ``2012``, or a month, ``"2012-06"``) cuts the range to the
releases in use then (:py:func:`idtrack.releases.in_use`, on :doc:`releases`). A list whose releases all lie outside it
has no range, and the sentence says which releases it fits and which were in use.


.. _dating-at-a-range:

Reading at a range
------------------

``from_release`` takes a :py:class:`idtrack.releases.ReleaseRange` as well as a release: the identifier is read at every
release of the range at which the graph holds it. Where the answers agree, that is the answer, read at the range;
where they differ, **the answer is the tie of the answers**, with the note ``answers_differ_in_range``, which names
which releases give which genes. One release of a range is never picked by a rule
the list cannot support.

.. code-block:: python

    from idtrack.releases import ReleaseRange

    result = api.convert("NAA38", from_release=ReleaseRange(74, 77), to_database="HGNC Symbol")
    print(result.status, result.read_at, result.genes)
    print(result.notes[-1].text)
    same = api.convert("ENSG00000161570", from_release=ReleaseRange(74, 76))
    print(same.status, same.read_at, same.read_at_given, same.genes)

.. code-block:: text

    tie 74-77 ('ENSG00000128534.9', 'ENSG00000183011.15')
    NAA38 answers differently inside the range read (at 74–75 ENSG00000128534.9; at 76–77 ENSG00000183011.15): the answer is the tie of those genes.
    converted 74-75 74-76 ('ENSG00000271503.7',)

HGNC gave ``NAA38`` to one gene until release 75 and to another from 76: read at 74 to 77, both are the answer.
``ENSG00000161570`` (a CCL5 id of GRCh37) exists at 74 and 75 and not at 76: it is read where it is held
(``read_at`` 74-75; ``read_at_given`` is the range you gave). An identifier held at no release of the range is read as
without a release, and says so (``read_at_fallback``, the note ``read_at_another_release``). Where some releases'
answers have an id in the database asked and others' genes have none, the answer is still the tie of every release's
genes (``result.genes``), the targets are the ids that exist, and the genes without one are listed in
``no_target_genes`` and named by the note ``answer_gene_without_id``, as within one release; the note
``answers_differ_in_range`` names the releases that give each gene. A range of one release is
that release; the releases of a range that the graph does not cover are not read.

``from_release="infer"`` dates first and reads at the range: a batch (:py:meth:`idtrack.API.convert_many`) is dated as
one list, and its provenance names the range and the dating:

.. code-block:: python

    table = api.convert_many(genes.identifiers, from_release="infer", to_database="HGNC Symbol")
    print(table.provenance.options["read_at"], table.provenance.options["dating"])

.. code-block:: text

    74-75 written at Ensembl 74 (December 2013) or 75 (February 2014), GRCh37; by its gene ids, 32738 of 32738 identifiers found

(The batch holds the file's ids only, which fit 74 and 75; the file's names would narrow it to 75, as
``api.date_list(genes)`` shows: give ``from_release=api.date_list(genes).range`` to read at the range of the whole
file.) A single identifier with ``"infer"`` is dated alone: it fits every release at which it is an identifier.

**The cost.** Reading at a range costs one conversion per release of the range: a list dated to one or two releases
costs one or two batches; a short list that cannot date itself is read at every release it fits, which is cheap because
the list is short. Dating itself reads each identifier at the runs of releases at which its readings change, about
12 seconds for a 10x feature file of 33,000 genes with its names on the human graph.


**From the command line**, ``idtrack date <graph> <file>`` prints a list's dating, and ``idtrack convert -f <file>
--from-release infer`` (or ``--from-year``) reads it at its range (:doc:`cli`).


.. _dating-constants:

The two stated defaults
-----------------------

Two numbers of this page are the package's stated defaults, each with its reason, not measured findings:

* :py:data:`idtrack.dating.DATABLE_YEARS` (3): the widest range, in years between the publication of its first and its
  last release, at which a list is datable. A list that cannot narrow its release below three years gives no reading at
  its date that a year of writing could not give as well.
* :py:data:`idtrack.releases.RELEASE_LAG_YEARS` (4): how many years before the period of writing a list can be at a
  release (:py:func:`idtrack.releases.in_use`): lists are written with references some years old.

Both are to be replaced by what the survey of public deposits measures: the width of the ranges of real feature files,
and the releases in use in each year.

What dating cannot do is on :doc:`limitations`: human lists made with a GRCh37 release after 75 are dated 74 to 75
(Ensembl serves GRCh37's annotation of 75 at every later release), and a list made of identifiers of several releases
fits no release alike.

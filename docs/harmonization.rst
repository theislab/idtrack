.. _harmonization:

=====================
Harmonizing Datasets
=====================

:py:class:`idtrack.harmonize.HarmonizeFeatures` brings the features (genes) of several ``.h5ad`` datasets, each written
at its own Ensembl release, into one feature space at one release, and merges the datasets into one AnnData. Each
dataset is read at its own date: by default it is dated from its own features (:doc:`dating`) and every feature is read
at the releases found. The merged object records where each feature was measured (``varm["idtrack_measured"]``), how
each dataset was read and what the call did (``uns["idtrack"]``), and, for every feature the call did not carry, why
(``var``). Nothing is dropped or rewritten silently, and a feature whose answer is a tie of several genes stays
unconverted unless you choose an option that takes one of them by a written rule.

The harmonizer needs the ``harmonize`` extra (anndata and scipy: ``pip install "idtrack[harmonize]"``,
:doc:`installation`). Its pure core (:py:func:`idtrack.harmonize.convert_features`,
:py:func:`idtrack.harmonize.feature_table`, :py:func:`idtrack.harmonize.output_plan`,
:py:func:`idtrack.harmonize.tie_rule`, :py:func:`idtrack.harmonize.taken_gene`) works on a list of names without files
and needs pandas only. ``idtrack harmonize`` runs it from the command line (:ref:`harmonization-command-line`).


A small example
---------------

Two toy datasets, one with symbols and an Ensembl id, one with a name that is no gene, on the human graph of 115
(:doc:`installation`):

.. code-block:: python

    import anndata as ad
    import numpy as np
    import pandas as pd

    from idtrack.harmonize import HarmonizeFeatures

    for name, genes in {"study_a": ["TP53", "BRCA1", "ENSG00000146648"], "study_b": ["TP53", "KRAS", "NOT_A_GENE"]}.items():
        X = np.arange(10 * len(genes), dtype=np.float32).reshape(10, len(genes))
        cells = pd.DataFrame(index=[f"cell_{i}" for i in range(10)])
        ad.AnnData(X=X, obs=cells, var=pd.DataFrame(index=genes)).write_h5ad(f"{name}.h5ad")

    harmonizer = HarmonizeFeatures(
        project_name="my_project",
        data_h5ad_dict={"study_a": "study_a.h5ad", "study_b": "study_b.h5ad"},
        project_local_repository="./harmonization",   # the result cache, one JSON file per dataset
        idtrack_local_repository="./idtrack_cache",   # the local repository that holds the graph
        to_release=115,
        organism="homo_sapiens",
        snapshot_release=115,
        to_database="HGNC Symbol",
        verbosity=0,
    )
    report = harmonizer.conversion_report()        # one row per input feature
    print(report[["dataset", "query_id", "status", "ensembl_gene", "final_id", "read_at"]].to_string())

    adata = harmonizer.unify_multiple_anndatas(features="union")   # or features="intersect"
    print(adata.var[["converted_id", "idtrack_status_study_a", "idtrack_status_study_b"]].to_string())
    print(adata.varm["idtrack_measured"].to_string())
    print(adata.uns["idtrack"]["datasets"]["study_a"]["dating"])

.. code-block:: text

       dataset         query_id        status        ensembl_gene final_id read_at
    0  study_a             TP53     converted  ENSG00000141510.20     TP53     115
    1  study_a            BRCA1     converted  ENSG00000012048.27    BRCA1     115
    2  study_a  ENSG00000146648     converted  ENSG00000146648.22     EGFR     115
    3  study_b             TP53     converted  ENSG00000141510.20     TP53     115
    4  study_b             KRAS     converted  ENSG00000133703.15     KRAS     115
    5  study_b       NOT_A_GENE  not_in_graph                 NaN      NaN     NaN
                       converted_id idtrack_status_study_a    idtrack_status_study_b
    ENSG00000012048.27        BRCA1              converted                       NaN
    ENSG00000133703.15         KRAS                    NaN                 converted
    ENSG00000141510.20         TP53              converted                 converted
    ENSG00000146648.22         EGFR              converted                       NaN
    NOT_A_GENE                  NaN                    NaN  unconverted_not_in_graph
                        study_a  study_b
    ENSG00000012048.27     True    False
    ENSG00000133703.15    False     True
    ENSG00000141510.20     True     True
    ENSG00000146648.22     True    False
    NOT_A_GENE            False     True
    cannot tell when it was written: its gene ids and symbols fit every release from 48 (December 2007) to 115 (September 2025) alike (two assemblies); 3 of 3 identifiers found

The constructor converts every feature of every dataset (the long part: :doc:`performance`) and caches the results;
the methods after it read them. The two toy datasets are too short to tell their release (their features fit every
release from 48 to 115 alike), so each is read as without a release: every feature at the target release, where it is
active (:ref:`harmonization-dates`).


.. _harmonization-dates:

Each dataset at its own date
----------------------------

``from_release_by_dataset`` says how each dataset's features are read; a dataset it does not name is read by the
default, ``"infer"``. It takes one reading for every dataset (``from_release_by_dataset=93``) or ``{name: reading}``:

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Reading
      - The dataset's features are read
    * - ``"infer"`` (default)
      - at the range of releases the dataset's own features date it to, where the dataset is datable (one assembly
        and at most three years: :py:meth:`idtrack.API.date_list`, :ref:`dating-a-list`); a dataset that cannot be
        dated is read as without a release (each feature at the target release where it is active there, else at
        the latest release where it is).
    * - a release, ``93``
      - at that release.
    * - a range, ``ReleaseRange(74, 75)`` or ``"74-75"``
      - at every release of the range (:ref:`dating-at-a-range`).
    * - a year or a month of writing, ``"2014"`` or ``"2014-06"``
      - at the range the dataset's features date it to within the releases in use then
        (:py:func:`idtrack.releases.in_use`), or, where it fits none of them, at those releases.

**When to give a release.** Give a release (or a range) when the features are one release's gene models, the features
of a count matrix made with that release's annotation: they are then read as that release wrote them and followed as
its models to the target, and an id still listed whose transcripts of that release are now mostly another gene's is
the first exception's tie (:ref:`harmonization-ties`). A release is never chosen for you: without one, the dataset is
read by the default.

At a range, each feature is read at every release of the range at which the graph holds it; where the releases give
the same answer that is the answer, and where they differ the answer is their tie (the note ``answers_differ_in_range``
says which release gives which gene), never one release picked. A feature that the graph holds at no release given is
read where the graph holds it, and ``idtrack_reason`` says so. Each dataset is read on its own, so a dataset is
harmonised the same alone and together with others. ``uns["idtrack"]["datasets"]`` records, per dataset, the reading
given (``from_release``), the releases read (``read_at``) and the dating's sentence (``dating``); ``idtrack_read_at``
gives the releases each feature was read at.

``from_database_by_dataset={"study_a": "HGNC Symbol"}`` reads a dataset's features as ids of that database (a symbol
that another database gives to another gene is then that database's gene, not a tie). Nothing is inferred on your
behalf: without it, a symbol that two databases give to two genes stands for both and is a tie.


The rules of the output
-----------------------

* **One converted gene is one feature,** named by its Ensembl gene id (with version) at the target release. Which gene
  a feature is, is decided as Ensembl genes (:py:attr:`idtrack.results.ConversionResult.genes`; the conversion asks for
  no other database), so the database of the output names never changes it. The gene's name in that database (default:
  the organism's first symbol database, :py:data:`idtrack.organisms.SYMBOL_DATABASES`) is in the column ``converted_id``
  of the merged AnnData (the argument ``converted_id_column`` names it) and in the column named after the database
  (``HGNC Symbol``) of each harmonised dataset (:py:meth:`idtrack.harmonize.HarmonizeFeatures.feature_harmonizer`);
  where a gene has several, the others are in ``<final database>_alternatives``. A gene without a name there has a
  missing value in that column and the status ``converted_no_final_id``: the final-database column never holds an
  Ensembl id, and a feature whose gene has no name there is that gene, never another gene that has one.
* **Nothing is dropped silently.** Every output feature has ``var["idtrack_status"]`` (per dataset in the merged
  object, ``idtrack_status_<dataset>``; the values of :py:data:`idtrack.harmonize.STATUSES`, below),
  ``var["idtrack_reason"]`` and the columns of its conversion (:ref:`harmonization-columns`). Unconverted features keep
  their input names; ``keep_unconverted=False`` (of
  :py:meth:`idtrack.harmonize.HarmonizeFeatures.unify_multiple_anndatas` and
  :py:meth:`idtrack.harmonize.HarmonizeFeatures.feature_harmonizer`) leaves them out. An unconverted name equal to a
  converted gene id is renamed ``unconverted:<name>``, so converted and unconverted measurements never share a row.
* **Several input features of one dataset on one gene** (an Ensembl merge, or two aliases; ``merge=`` of the same two
  methods): ``merge="sum"`` adds them up (right for counts; status ``merged``); ``merge="flag"`` (default, for
  normalised data, where a sum has no meaning) keeps the feature that names the gene itself as the gene's feature
  and flags the others (``unconverted_merge_partner``).
* **Names made unique by single-cell tools** (``SRF.1`` beside ``SRF`` in one dataset) are copies of the name they
  repeat (:ref:`reading-rules`); ``idtrack_reason`` names the feature copied.
* ``api=`` passes an :py:class:`idtrack.API` whose graph is already loaded; without it, the graph is loaded only
  when some dataset is not in the result cache.


Statuses
--------

Each status is a function of the conversion's fields (:py:class:`idtrack.results.ConversionResult`) and of the output
rules above:

.. list-table::
    :header-rows: 1
    :widths: 26 20 54

    * - ``var["idtrack_status"]``
      - ``conversion_report()``
      - The feature, from the conversion's fields
    * - ``converted``
      - ``converted``
      - is one gene (``result.genes`` holds one, or an option took one of a tie), named in the final database.
    * - ``converted_no_final_id``
      - ``converted_no_final_id``
      - is one gene that has no id in the final database (``converted_id`` is missing).
    * - ``merged``, ``merged_no_final_id``
      - ``converted``, ``converted_no_final_id``
      - is the sum of several input features of one gene (``merge="sum"``).
    * - ``unconverted_merge_partner``
      - ``converted``, ``converted_no_final_id``
      - shares its gene with another input feature that names the gene itself (``merge="flag"``).
    * - ``unconverted_tie``
      - ``tie``
      - stands for several genes (``result.genes`` holds several) and no option took one: :ref:`harmonization-ties`.
    * - ``unconverted_unresolved``
      - ``unresolved``
      - is in the graph but has no gene at the target release (``result.graph_id`` set, ``result.genes`` empty).
    * - ``unconverted_not_in_graph``
      - ``not_in_graph``
      - is no identifier of the graph, or an id with a version the graph does not hold (``result.graph_id`` is
        ``None``: the status ``not_found`` or ``unknown_version``).
    * - ``unconverted_missing_value``
      - ``missing_value``
      - is a spelling of a missing value (``nan``, ``NA``, ...), which is never a gene (``result.error`` a
        ``MissingValueError``).
    * - ``unconverted_error``
      - ``error``
      - raised an error that concerns it alone, a search over its budget (``result.error``).

:ref:`concept-statuses` maps these to the statuses of a conversion.


.. _harmonization-ties:

Ties, by a written rule
-----------------------

A feature whose answer is a tie of several genes is kept unconverted (``unconverted_tie``): IDTrack never chooses
silently. ``idtrack_tie`` names the rule that made the tie (:py:data:`idtrack.harmonize.TIE_RULES`), read from the
conversion's rows of evidence by :py:func:`idtrack.harmonize.tie_rule` with the engine's own reading of the rows
(:ref:`concept-ranking`):

.. list-table::
    :header-rows: 1
    :widths: 22 78

    * - ``idtrack_tie``
      - The tie
    * - ``first_exception``
      - The id read is still listed at the target release and one other gene holds strictly more of the transcripts it
        had at the release read (rule D): the tie of the id and that gene.
    * - ``record``
      - Ensembl's gene record names several genes, the recorded successors (rule B).
    * - ``content``
      - The record names no gene and the transcripts of the gene read name several genes alike (rule B).
    * - ``place``
      - The record and the transcripts name no gene, and several genes lie at the identical place (rule B).
    * - ``shared_identifier``
      - Every kind of statement is silent and shared identifiers lead to several genes (rule J).
    * - ``readings``
      - The string is read as several genes at the release read, and their answers are joined.
    * - ``range``
      - Read at a range of releases, the releases give different answers (the note ``answers_differ_in_range``).
    * - ``unstated``
      - The result states no rows of evidence from which the rule can be read.

Two options, off by default, each take one gene of one kind of tie by a written rule. Each is a function of the
conversion's rows of evidence (the rows of content and of place that such a tie carries), never a second search; each
is recorded in ``uns["idtrack"]["options"]``, and ``idtrack_taken_by`` and the report (:ref:`harmonization-report`)
name the features it moved. No option acts on any other tie.

``take_transcript_holder=True``
    For an id still listed whose transcripts of the release read are now mostly another gene's, take the gene that
    holds the transcripts, within one assembly: of the first exception's tie, where the dataset's release was given,
    and of an id that answers itself with the note ``id_kept_content_moved``, where the dataset is read without a
    release given; the holder is read from the note and the conversion's rows of content. Without the option such an
    id is converted to itself, and the report counts it (section ``first_exception``, ``id_kept_content_moved``).
    **What is measured** (the benchmark
    repository's experiment ``contests``, ``first_exception``, and its table ``first_exception_detector.tsv``): within
    one assembly the gene that holds the transcripts receives the molecules when the reads are counted again against
    the target release's annotation: for 63 of 66 human genes judged by molecules (Wilson 95 % interval 87.5 to
    98.4 %), and 19 of 19 on genes no earlier library judged; of 77 expressed human genes the rule flags, the molecules
    of 74 moved, each to the gene that holds the transcripts. The answer stays a tie because the fresh genes are fewer
    than the 30 judged units the package's bar asks before a rule decides, and because the id is what Ensembl's record
    names; for a count matrix whose reads would be counted again, the holder is where the molecules go.

``take_nearest_successor=True``
    For a tie of recorded successors, take the successor at the old gene's nearest place (identical before each covering
    half of the other before any overlap), where exactly one lies nearest; with two equally near, or no place compared,
    the tie stays. **What is measured** (the experiment ``contests``, ``nearest_place_as_separator``): on the organisms
    the rules were developed on, the nearest place is the naming committee's gene for 84 of 93 human and 958 of 968
    mouse ids through a change of assembly; on the organism held out, zebrafish, it is right for 294 of 403 (73.0 %,
    68.4 to 77.1), against a line written before any of its ids was judged: **the rule did not hold on the organism
    held out**, most of its misses in families of tandem copies, and it is offered as a choice, not as the package's
    answer.

.. code-block:: python

    holder = HarmonizeFeatures(
        project_name="my_project",
        data_h5ad_dict={"study_a": "study_a.h5ad", "study_b": "study_b.h5ad"},
        project_local_repository="./harmonization",
        idtrack_local_repository="./idtrack_cache",
        to_release=115,
        organism="homo_sapiens",
        snapshot_release=115,
        take_transcript_holder=True,
        verbosity=0,
    )
    print(holder.provenance()["options"])

.. code-block:: text

    {'merge': 'flag', 'keep_unconverted': True, 'take_transcript_holder': True, 'take_nearest_successor': False}


.. _harmonization-columns:

What the output records
-----------------------

``var`` of a harmonised dataset holds, beside ``idtrack_status`` and ``idtrack_reason``, the columns of the feature's
conversion, each a function of the conversion's fields, as a conversion table writes them
(:py:data:`idtrack.results.STANDARD_COLUMNS`); in the merged object each is kept per dataset (``<column>_<dataset>``),
missing where the dataset lacks the feature. For a feature summed from several inputs, each column holds each input's
value in the order of ``Query ID``, ``;``-joined.

.. list-table::
    :header-rows: 1
    :widths: 26 74

    * - Column
      - From the conversion (:py:class:`idtrack.results.ConversionResult`)
    * - ``Query ID``
      - ``query_id``: the input name.
    * - ``matching_ensembl_gene``
      - the gene: the one gene of ``genes``, or the one an option took.
    * - ``idtrack_read_at``
      - ``read_at``: the release or the range the feature was read at (``93``, ``74-75``).
    * - ``idtrack_route``
      - ``route``: what the answer rests on (:py:data:`idtrack.results.ROUTES`).
    * - ``idtrack_change``
      - ``change``: what became of the feature between ``read_at`` and the target (:py:data:`idtrack.results.CHANGES`).
    * - ``idtrack_decided_by``
      - ``decided_by``: the kind of statement that decided the answer (:py:data:`idtrack.results.DECIDED_BY`).
    * - ``idtrack_agreement``
      - ``agreement``: how many independent origins agree on it (:py:data:`idtrack.results.AGREEMENTS`).
    * - ``idtrack_class``
      - ``answer_class``: the class of the answer (:py:func:`idtrack.results.class_of`).
    * - ``idtrack_record_answer``
      - ``record_answer``: what Ensembl's gene record alone gives.
    * - ``idtrack_candidates``
      - the number of ``candidates``.
    * - ``idtrack_notes``
      - the codes of ``notes`` (:py:data:`idtrack.results.NOTE_CODES`).
    * - ``idtrack_tie``
      - the rule that made a tie (:py:func:`idtrack.harmonize.tie_rule`), from ``evidence``.
    * - ``idtrack_taken_by``
      - the option that took a gene of the tie (:py:func:`idtrack.harmonize.taken_gene`), from ``evidence``.

``varm["idtrack_measured"]`` of the merged object is a table of features by datasets (one column per dataset, in the
order of ``data_h5ad_dict``): ``True`` where the dataset has the feature, so that its values there were measured;
``False`` where the merged object fills it (with zeros in ``features="union"``). A zero of a filled feature is not a
measurement: mask it (``adata.varm["idtrack_measured"]["study_b"]``) before comparing a gene between datasets.

``uns["idtrack"]`` (:py:meth:`idtrack.harmonize.HarmonizeFeatures.provenance`) holds the package's version, the graph
(organism, releases, format and content digest), the target release and database, the options of the call (``merge``,
``features``, ``keep_unconverted``, ``take_transcript_holder``, ``take_nearest_successor``) and, per dataset, the
reading given, the releases read, the dating, and its features counted by status (input features, ``by_status``, and
output features, ``output_by_status``), by the rule of each tie (``ties_by_rule``), by the option that took a gene
(``taken_by``), and the ids converted to themselves with the note ``id_kept_content_moved``
(``ids_kept_content_moved``). Each harmonised dataset of
:py:meth:`~idtrack.harmonize.HarmonizeFeatures.feature_harmonizer` holds its own.


.. _harmonization-report:

The report
----------

:py:meth:`idtrack.harmonize.HarmonizeFeatures.report` counts the input features per dataset and over all datasets (the
rows whose ``dataset`` is missing): by status; the ties by the rule that made them; the ids still listed whose
transcripts are now mostly another gene's (section ``first_exception``: ``tie``, the first exception's tie of a
release given, and ``id_kept_content_moved``, an id converted to itself with that note); the features each option took
a gene of; and the features with a gene by route. With ``counts="X"`` or the name of a layer that holds raw counts, it
also sums each row's values over the cells (each dataset's file is then read whole), so that a reader sees how many
molecules each class holds, not only how many features.

.. code-block:: python

    print(harmonizer.report(counts="X").to_string())

.. code-block:: text

       dataset section         value  features  counts
    0  study_a  status     converted         3   435.0
    1  study_a   route       same_id         3   435.0
    2  study_b  status     converted         2   280.0
    3  study_b  status  not_in_graph         1   155.0
    4  study_b   route       same_id         2   280.0
    5      NaN  status     converted         5   715.0
    6      NaN  status  not_in_graph         1   155.0
    7      NaN   route       same_id         5   715.0


Three public datasets
---------------------

Three public 10x Genomics PBMC datasets made with three references (:doc:`dating` gives the first two's addresses):
``pbmc3k`` (2016, GRCh37), ``pbmc_1k_v3`` (2018) and ``500_PBMC_3p_LT_Chromium_X``
(``https://cf.10xgenomics.com/samples/cell-exp/6.1.0/500_PBMC_3p_LT_Chromium_X/500_PBMC_3p_LT_Chromium_X_filtered_feature_bc_matrix.tar.gz``),
each read as an AnnData by its gene ids and, apart, by its symbols (repeated symbols made unique as scanpy does),
harmonised to 115 on the human graph, once with the releases of their references given (75, 93 and 98) and once read
by the default:

.. list-table::
    :header-rows: 1
    :widths: 16 10 16 14 26 10 8

    * - Dataset, by
      - Features
      - Read at (the default)
      - With a gene (no symbol)
      - Ties, by rule
      - Unresolved
      - Molecules kept
    * - ``pbmc3k``, ids
      - 32,738
      - 74-75
      - 31,767 (6,716)
      - 102: record 50, shared identifier 50, content 2
      - 869
      - 99.67 %
    * - ``pbmc_1k_v3``, ids
      - 33,538
      - 92-93
      - 33,283 (7,509)
      - 107: first exception 88, record 14, shared identifier 5
      - 148
      - 98.44 %
    * - ``500_PBMC_3p_LT``, ids
      - 36,601
      - 98
      - 36,397 (10,239)
      - 67: first exception 54, record 12, shared identifier 1
      - 137
      - 98.79 %
    * - ``pbmc3k``, symbols
      - 32,738
      - 75
      - 31,780 (6,656)
      - 132: record 51, readings 45, shared identifier 33, content 3
      - 826
      - 99.66 %
    * - ``pbmc_1k_v3``, symbols
      - 33,538
      - 93
      - 33,268 (7,499)
      - 122: first exception 88, readings 16, record 14, shared identifier 4
      - 148
      - 98.43 %
    * - ``500_PBMC_3p_LT``, symbols
      - 36,601
      - 98
      - 36,386 (10,232)
      - 78: first exception 56, record 12, readings 10
      - 137
      - 98.78 %

The answers are the same with the releases given and by the default: each dataset dates itself to its reference's
release (by its ids, ``pbmc3k`` fits 74 and 75 alike and ``pbmc_1k_v3`` 92 and 93, which answer alike). "Molecules
kept" is the share of each dataset's molecules in the merged object of ``features="intersect"``, ``merge="sum"`` and
``keep_unconverted=False`` (29,741 genes by ids, 29,695 by symbols). The first exception's ties (88 and 54 ids by ids,
8,190 molecules) arise in the two GRCh38 datasets only: ``pbmc3k`` is read on GRCh37, across a change of assembly,
where the id stands and the note ``id_kept_content_moved`` marks it (217 ids by ids, 3,961 molecules; the report's
section ``first_exception``). ``take_transcript_holder=True`` takes the gene that holds the transcripts for exactly
those ties (88 and 54); ``take_nearest_successor=True`` takes a successor for 46, 12 and 10 ties of the record. The
union holds 37,550 features by ids, 29,836 of them measured in all three datasets (``varm["idtrack_measured"]``).
Each harmonizer was constructed in 328 s (releases given) and 485 s (the default, which dates each dataset and reads
the two-release ranges at both releases) by ids, 414 s and 472 s by symbols, with the graph loaded once
(``api=``); the process's peak was 6.5 GB, the graph's share of it 3.8 GB.


.. _harmonization-command-line:

On the command line
-------------------

``idtrack harmonize`` (:doc:`cli`) harmonises ``.h5ad`` files into one, each dataset named by its file's name:

.. code-block:: text

    idtrack harmonize human study_a.h5ad study_b.h5ad --out merged.h5ad --from-release study_a=93 \
        --take-transcript-holder --report report.tsv --counts X

``--from-release NAME=RELEASE`` takes a release, a range (``74-75``) or ``infer`` (the default), ``--from-year
NAME=YEAR`` a year or a month of writing; ``--report`` writes the report as a table after the provenance's comment
lines.


Merging the datasets
--------------------

:py:meth:`idtrack.harmonize.HarmonizeFeatures.unify_multiple_anndatas` merges the harmonised datasets without losing or
rewriting anything by default: ``features="union"`` keeps every feature of any dataset (zeros in ``X`` and in every
layer where a dataset lacks it, and ``False`` in ``varm["idtrack_measured"]``; ``"intersect"`` keeps the features of
every dataset); ``obs`` keeps every column of any dataset (``obs_join="outer"``; a dataset without a column has missing
values there; ``obs_join="inner"`` keeps only the common columns, and ``obs_columns_to_keep`` selects among them);
every ``var`` column is kept (one column where the datasets agree on each feature, else one per dataset,
``<column>_<dataset>``); layers, ``obsm``, ``obsp`` and ``uns`` entries that every dataset has are carried over, and
``X`` keeps its dtype. ``raw`` is dropped, because its features are not harmonised: keep raw counts in a layer. The
column ``handle_anndata`` of ``obs`` names each cell's dataset.


The result cache
----------------

The conversions of each dataset are stored in ``project_local_repository`` as one JSON file per dataset. A stored file
is used only if it was written in the same format of the cache, under the same rules of conversion
(:py:data:`idtrack.settings.RULES_VERSION`, raised with every change of an answer), for the same graph (its content
digest) and the same feature names, organism, final database, target release and reading of the dataset (as given:
``"infer"``, a release, a range or a time of writing); anything else is converted again and the file replaced. The
options of ties are applied to the stored conversions and need no conversion again. Reading the cache back takes about
as long as converting again (:ref:`known-costs`). For a complete workflow on real datasets, see
:doc:`_notebooks/04_tutorial_harmonization`.

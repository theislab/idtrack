.. _crosswalks:

===========================
A Whole Release, as a Table
===========================

A portal, a consortium or a reader who works in R often needs one table: every gene id of the release their data were
annotated with, and what became of each at a later release. :py:meth:`idtrack.API.crosswalk` (``idtrack crosswalk``
on the command line) writes it: every gene id (without its version) active at the earlier release, by default those
no longer active at the later one, converted from the earlier release to the later, each with its class and the
conversion's own words beside it. A crosswalk adds a class to conversions and never decides a gene.

The example uses the released human graph of 115 (:doc:`installation`).


.. _crosswalks-example:

An example
----------

.. code-block:: console

    $ idtrack crosswalk human 110 114 --out crosswalk_110_114.tsv

.. code-block:: text

    crosswalk_110_114.tsv	1254 gene ids of 110 at 114
    merged_into_present	1046
    retired	136
    replaced	33
    restored_by_transcript	27
    inferred	10
    tie	2

From Python:

.. code-block:: python

    from idtrack import API, report

    api = API.load(API.graph_path("homo_sapiens", 115, "./idtrack_cache"))
    walked = api.crosswalk(110, 114)                     # all_ids=True: every gene id of 110
    print(walked.table["report_class"].value_counts())
    report.write_table(walked.table, walked.provenance, "crosswalk_110_114.tsv")   # or .parquet

A row of each class (some columns; ``-`` stands for an empty cell):

.. code-block:: text

    old_id           old_symbol  report_class            new_ids                                                new_symbols  new_at_old_release  decided_by         ensembl_scores  place
    ENSG00000148362  PAXX        replaced                ENSG00000310560.1                                      PAXX         no                  record             0.99            identical
    ENSG00000131484  -           merged_into_present     ENSG00000267198.2                                      -            yes                 record             0.99            overlap
    ENSG00000224287  MSL3P1      restored_by_transcript  ENSG00000293137.2                                      MSL3B        no                  content            -               half
    ENSG00000235795  -           inferred                ENSG00000162695.13                                     SLC30A7      yes                 shared_identifier  -               overlap
    ENSG00000169763  PRYP3       retired                 -                                                      -            -                   -                  -               -
    ENSG00000002079  MYH16       tie                     ENSG00000293408.1;ENSG00000293560.3;ENSG00000310567.1  ;MYH16;      no;no;no            tie                ;;              overlap;half;overlap


.. _crosswalks-classes:

The classes
-----------

Each row's class (``report_class``, a key of ``REPORT_CLASSES["crosswalk"]``, :py:func:`idtrack.report.crosswalk_class`)
is a function of the fields of its conversion (:doc:`concepts`), in this order:

.. list-table::
    :header-rows: 1
    :widths: 24 76

    * - Class
      - The conversion's fields
    * - ``retired``
      - ``status`` ``unresolved``: no gene at the later release.
    * - ``split``
      - ``status`` ``tie``, and Ensembl's gene record is the kind of statement that spoke first and names several genes
        (rule B: the record's genes, returned together).
    * - ``tie``
      - Any other ``status`` ``tie``: the first exception (the id and the gene that holds more of its transcripts), or
        the content or the place naming several genes.
    * - ``restored_by_transcript``
      - One gene, ``decided_by`` ``content``: the record ends, and the gene that holds the transcripts of the gene read
        at the later release is the answer.
    * - ``inferred``
      - One gene, ``decided_by`` ``place`` (the gene at the identical place) or ``shared_identifier`` (a gene that carried
        the same identifier): IDTrack's inference, named in the column ``inferred_by``.
    * - ``same``
      - One gene, decided by the record (``decided_by`` ``record`` or ``same_release``), and it is the id itself: only
        with ``all_ids``, for an id active at both releases.
    * - ``merged_into_present``
      - One gene decided by the record, another id that was already active at the earlier release ("merged into a gene
        your data already hold").
    * - ``replaced``
      - One gene decided by the record, another id that was not active at the earlier release.

The column ``new_at_old_release`` says for every gene of every answer whether its id was active at the earlier
release, so that a count policy that turns on it applies to every class. The design of this table spoke of three tiers
and of the product of Ensembl's scores along a path; the classes read the fields of the answer instead:

.. list-table::
    :header-rows: 1
    :widths: 40 60

    * - Word of the design
      - What the table holds
    * - the transcript record (tier 2)
      - ``restored_by_transcript``: ``decided_by`` ``content``
    * - an inferred link (tier 3) and its rule
      - ``inferred``, with ``inferred_by`` ``place`` or ``shared_identifier``
    * - a split
      - ``split``: a tie of the genes Ensembl's gene record names
    * - Ensembl's score along the path
      - ``ensembl_scores``: the scores of the events of the record's rows, per gene, listed, never multiplied
    * - the links of the path
      - ``links``: the kinds of evidence that name the answer's genes (:py:data:`idtrack.results.EVIDENCE_KINDS`)
    * - the place of old and new
      - ``place``: how near each new gene's place is to the old gene's (:py:data:`idtrack.results.PLACE_CLASSES`)


.. _crosswalks-columns:

The columns
-----------

:py:data:`idtrack.crosswalk.CROSSWALK_COLUMNS`, in order: ``old_id``, ``old_version``, ``old_symbol``
(the organism's authority symbol at the earlier release), ``old_release``, ``new_release``, ``report_class``,
``new_ids`` and ``new_symbols`` (the genes of the answer and their symbols at the later release, ``;``-joined in one
order), ``new_at_old_release``, the conversion's ``status``, ``route``, ``decided_by``, ``inferred_by``, ``agreement``,
``class`` (the class of the answer, :doc:`concepts`) and ``record_answer`` (what Ensembl's gene record alone gives),
``links``, ``ensembl_scores``, ``place``, ``path`` (what the answer rests on, in one line) and ``notes`` (the codes of
the conversion's notes, :doc:`notes`). A later release first walks the history backwards (``api.crosswalk(114,
110)``). The table is written with the provenance's comment lines (TSV) or in a Parquet file's metadata (the extra
``parquet``) by :py:func:`idtrack.report.write_table`.


.. _crosswalks-files:

Crosswalks as files
-------------------

For readers who never install IDTrack, a release attaches crosswalks as files, written by ``tools/make_crosswalks.py``
(``tools/README.md``): every consecutive pair of an organism's releases and the pairs resources pin, as TSV and
Parquet, with a manifest that gives each file's pair, rows, bytes, sha256 and the sha256 of its table alone (equal
between two runs of one version on one graph).

On the human graph of 115, the 67 consecutive pairs of releases 48 to 115 hold 39,562 gene ids that the next release
no longer lists (10.6 MB as TSV): the tool writes them in 149 s with 2.3 GB of memory, the graph's load included. One
pair of every gene id takes longer: 71,440 gene ids of 110 at 114 in 139 s.

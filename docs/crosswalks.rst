.. _crosswalks:

===========================
A Whole Release, as a Table
===========================

A portal, a consortium or a reader who works in R often needs one table: every gene id of the release their data were
annotated with, and what became of each at a later release. :py:meth:`idtrack.API.crosswalk` (``idtrack crosswalk``
on the command line) writes it: every gene id (without its version) active at the earlier release, by default those
no longer active at the later one, converted from the earlier release to the later, each with its class and the
conversion's own words beside it. A crosswalk adds a class to conversions and never decides a gene.

Each id is read as the earlier release wrote it and followed as that release's model of the gene (``from_release``
given, :doc:`concepts`): the table says what became of what the earlier release called so, the question of a table whose
features are one release's models, not what a label denotes today.

The example uses the released human graph of 116 (:doc:`installation`).


.. _crosswalks-example:

An example
----------

.. literalinclude:: examples/crosswalks/01_command_line.out
    :language: console

From Python:

.. literalinclude:: examples/crosswalks/02_python.py
    :language: python

.. literalinclude:: examples/crosswalks/02_python.out
    :language: text

A row of each class:

.. literalinclude:: examples/crosswalks/03_rows.py
    :language: python

.. literalinclude:: examples/crosswalks/03_rows.out
    :language: text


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
    * - ``error``
      - ``status`` ``error``: the conversion raised (an exceeded budget); the row's ``notes`` say so.
    * - ``retired``
      - ``status`` ``unresolved`` (or ``not_found``, ``unknown_version``): no gene at the later release.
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
release, so that a count policy that turns on it applies to every class.


.. _crosswalks-columns:

The columns
-----------

:py:data:`idtrack.crosswalk.CROSSWALK_COLUMNS`, in order: ``old_id``, ``old_version``, ``old_symbol`` (the organism's
authority symbol at the earlier release), ``old_release``, ``new_release``, ``report_class``, ``new_ids`` and
``new_symbols`` (the genes of the answer and their symbols at the later release, ``;``-joined in one order),
``new_at_old_release``, the conversion's ``status``, ``route``, ``decided_by``, ``inferred_by``, ``agreement``,
``class`` (the class of the answer, :doc:`concepts`) and ``record_answer`` (what Ensembl's gene record alone gives),
``links``, ``ensembl_scores`` (per gene of the answer, the scores Ensembl gave the events of its record's rows, listed
as given, never multiplied), ``place``, ``path`` (what the answer rests on, in one line) and ``notes`` (the codes of the
conversion's notes, :doc:`notes`). With the later release first (``api.crosswalk(114, 110)``), the history is walked
backwards and each class reads in that direction: ``retired`` is then an id of 114 that no gene of 110 precedes. The
table is written with the provenance's comment lines (TSV) or in a Parquet file's metadata (the extra ``parquet``) by
:py:meth:`idtrack.results.Crosswalk.to_tsv` and :py:meth:`~idtrack.results.Crosswalk.to_parquet`; as JSON,
``walked.to_dict()`` (:py:meth:`~idtrack.results.Crosswalk.to_dict`) holds ``table``, one object per row with the
columns in order (the two releases as integers, every other cell the string the TSV holds), and ``provenance``, and
:py:meth:`~idtrack.results.Crosswalk.from_dict` reads it back with the table's dtypes.


.. _crosswalks-files:

Crosswalks as files
-------------------

For readers who never install IDTrack, a release attaches crosswalks as files, written by ``tools/make_crosswalks.py``
(``tools/README.md``): every consecutive pair of an organism's releases and the pairs resources pin, as TSV and Parquet,
with a manifest (``crosswalk_<organism>_manifest.json``) that gives each file's pair, rows, bytes, sha256 and the sha256
of its table alone (equal between two runs of one version on one graph).

The manifest also gives each file's counts per class and the seconds it took, and the peak memory of the run;
``tools/README.md`` states the time and memory of a whole organism.

A GitHub release holds at most 1,000 files, so the release attaches, for every organism, its manifest and one archive
of the tables the manifest lists, ``crosswalk_<organism>.tar.gz`` (organisms by their production names, as in the
files' names). The archive holds the tables at its top level, without a folder, each under the name its manifest
lists. The tables of the five organisms the web app serves (human, mouse, pig, rhesus and cynomolgus macaque) are
also attached singly, the same files as in their archives, so that the web app can link each table at an address of
its own (``.../download/v0.2.0/crosswalk_homo_sapiens_115_116.tsv``). To read an organism's tables, download the
archive and the manifest from the release (``SETUP.md`` of the repository, section Release,
says how the archive is made), unpack the archive and check every file against the manifest; for cynomolgus:

.. code-block:: bash

    base=https://github.com/theislab/idtrack/releases/download/v0.2.0
    curl -L -O $base/crosswalk_macaca_fascicularis.tar.gz -O $base/crosswalk_macaca_fascicularis_manifest.json
    mkdir crosswalks && tar -xzf crosswalk_macaca_fascicularis.tar.gz -C crosswalks && cd crosswalks
    python -c "import json, sys; [print(f['sha256'], f['file'], sep='  ') for f in json.load(open(sys.argv[1]))['files']]" \
        ../crosswalk_macaca_fascicularis_manifest.json | sha256sum -c --quiet && echo "every file is right"

The last line prints ``every file is right`` when every file the manifest lists is there with its sha256; otherwise
``sha256sum`` names each file that differs or is missing and exits with status 1 (on macOS, ``shasum -a 256 -c``
reads the same lines).

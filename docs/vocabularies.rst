.. _vocabularies:

=================================
Onto a Model's Fixed Vocabulary
=================================

A model trained on gene expression reads a fixed list of genes, its vocabulary, written at one release; a dataset to
feed it was written at another. Joined by equal strings, a feature whose id or name changed feeds nothing, the model's
token for its gene stays zero although the gene was measured, and a name that moved feeds another gene's token.
:py:meth:`idtrack.API.map_to_vocabulary` (``idtrack vocab`` on the command line) carries the dataset's features onto the
vocabulary's tokens through the identifier history, with a written rule for the features that reach several tokens, and
its :py:meth:`~idtrack.results.VocabularyMap.apply` sums a count matrix into the vocabulary's order with a mask of the
tokens that were measured. :py:meth:`idtrack.API.vocabulary_card` describes a vocabulary in the terms a model card can
print.

The examples use the released human graph of 115 (:doc:`installation`), the 2016 10x dataset ``pbmc3k`` of
:doc:`joining` and, as the vocabulary, the gene ids of Geneformer's second token dictionary
(``token_dictionary_gc104M.pkl`` of ``https://huggingface.co/ctheodoris/Geneformer``), one id per line in
``tokens.txt``.


.. _vocabularies-map:

The map
-------

.. code-block:: python

    from scipy import io

    from idtrack import API, read_gene_list

    api = API.load(API.graph_path("homo_sapiens", 115, "./idtrack_cache"))
    features = read_gene_list("pbmc3k/filtered_gene_bc_matrices/hg19")    # in the order of the matrix's rows
    tokens = read_gene_list("tokens.txt")
    mapped = api.map_to_vocabulary(features, tokens)                         # ties="none"
    print(mapped.provenance.options["vocabulary_read_at"], mapped.provenance.options["to_release"])
    for name, entry in mapped.report()["classes"].items():
        print(name, entry["features"], int(entry["counts"]))
    counts = io.mmread("pbmc3k/filtered_gene_bc_matrices/hg19/matrix.mtx").T.tocsr()   # cells by features
    x, measured = mapped.apply(counts)                                       # cells by tokens, and the mask
    print(x.shape, int(measured.sum()), int(x.sum()), int(counts.sum()))

.. code-block:: text

    110-113 113
    fed 18973 6134318
    fed_after_history 307 1463
    dropped 13153 224819
    zero_filled 226 29479
    another_token 0 0
    tie 79 552
    (2700, 20271) 19184 6165260 6390631

The tokens date to Ensembl 110 to 113, so the map's release is 113; the features of 2014 are read at 74 or 75. Of the
32,738 features, 18,973 feed the token of their own id; 307 feed a token only through history that another feature
fills by its id; 226 feed a token that exact matching would leave empty although it was measured (29,479 molecules);
79 reach several tokens and, under the default policy, feed none; 13,153 reach no token (the vocabulary holds no token
for their gene). 19,184 tokens receive a measured feature, and 96.5 % of the matrix's molecules reach a token.
Mapping took 291 s and applying the map to the sparse matrix 0.03 s (2.0 s for the dense one), with 3.0 GB of memory,
on the human graph of 115.

**How a feature feeds a token.** The tokens are read as a gene list: dated from their own identifiers
(``vocabulary_release="infer"``, :doc:`dating`) unless a release or a range is given, and carried to the vocabulary's
release, the last release of their range, at which each token is its own gene. The features are read as IDTrack reads a
list (dated from their own identifiers unless ``from_release`` says otherwise) and carried to the same release. A
feature feeds the tokens of the genes its answer names:

- one token: the feature feeds it;
- several: where the feature's answer is one gene and one of that gene's tokens is written as the feature is (the
  same string, or the same gene id without its version), that token; otherwise (a tie of genes, or two tokens of one
  gene neither written so) the **tie policy** decides (:py:data:`idtrack.results.TIE_POLICIES`): ``none``, the
  default, feeds none of them and the report counts the feature (IDTrack never chooses); ``split`` divides the
  feature's counts equally among the tokens; ``each`` gives its counts to every one. The policy is recorded in the
  provenance (``ties``);
- none: the feature is dropped.

The map (:py:class:`idtrack.results.VocabularyMap`) holds ``index`` (each feature's token, or ``-1``), ``plan`` (one
row per feature fed into a token, with its weight), ``measured`` (the tokens a measured feature reaches), ``table``
(per feature the standard columns of its conversion and :py:data:`idtrack.vocabulary.VOCABULARY_COLUMNS`), ``ties``
and the provenance. A sequence of features (``adata.var_names``) is taken position by position, so that the map's
positions are the matrix's columns; a file is read as a gene list, without the rows it sets apart.


.. _vocabularies-classes:

The classes
-----------

Each feature's class (``report_class``, a key of ``REPORT_CLASSES["vocab"]``,
:py:func:`idtrack.report.vocabulary_class`) compares the tokens it feeds with those **exact matching** would give it
(the tokens written as the feature is: the same string, or the same gene id without its version):

.. list-table::
    :header-rows: 1
    :widths: 22 78

    * - Class
      - The feature
    * - ``fed``
      - Feeds one token, and exact matching gives it that token.
    * - ``fed_after_history``
      - Feeds one token that exact matching gives it not, but gives another feature: the token is fed either way, this
        feature only through history.
    * - ``zero_filled``
      - Feeds one token that exact matching gives no feature: under exact matching the token would hold zeros though its
        gene was measured.
    * - ``another_token``
      - Feeds one token; exact matching would feed it to another gene's token.
    * - ``tie``
      - Reaches several tokens and is fed by the tie policy (with ``none``, to no token).
    * - ``dropped``
      - Reaches no token: no gene at the vocabulary's release, or a gene the vocabulary has no token for.
    * - ``error``
      - Its conversion raised.

``mapped.report()`` (:py:meth:`idtrack.results.VocabularyMap.report`) counts the classes by features and, where the
features carry counts (a 10x matrix folder), by counts; the tokens measured and not; the features the tie policy
decided; and the most counted dropped features.


.. _vocabularies-apply:

Applying the map to a matrix
----------------------------

``mapped.apply(data)`` (:py:meth:`idtrack.results.VocabularyMap.apply`) takes an AnnData object (its ``X``) or a matrix
of cells by features, whose columns are the map's features in order, and returns the matrix of cells by tokens, each
token the sum of its plan's features times their weights, with ``measured``. A sparse matrix gives a sparse (CSR)
matrix, a dense one a NumPy array; counts stay integers where every weight is 1 and are floats under ``split``. A zero
of a token that ``measured`` marks is a measured zero; a token it does not mark was not measured.


.. _vocabularies-card:

The vocabulary's card
---------------------

:py:meth:`idtrack.API.vocabulary_card` (``--card`` on the command line, as JSON:
:py:func:`idtrack.vocabulary.card_data`) gives the fields a model card can print so that a reader can tell which genes a
model's tokens are:

- ``sha256``: the digest of the tokens as given, one per line, UTF-8, each line ended by a newline;
- ``size``: the number of tokens;
- ``dated``: the vocabulary dated as a gene list (:py:class:`idtrack.results.ListDate`): the range of releases its
  tokens fit, and whether it can tell its release (a vocabulary made from two references spans two assemblies);
- ``fates``: the tokens per change (:py:data:`idtrack.results.CHANGES`) when read at their range and carried to the
  graph's snapshot release, ``none`` for a token without a change (not found);
- ``two_tokens``: the genes that two or more tokens reach, with the tokens, their positions and the cause
  (:py:data:`idtrack.vocabulary.TWO_TOKEN_CAUSES`: one id written twice, an LRG record beside its gene, a name and an
  id, ids that history carries to one gene, two names).

On the command line, with the card:

.. code-block:: console

    $ idtrack vocab human pbmc3k/filtered_gene_bc_matrices/hg19 tokens.txt --card card.json

.. code-block:: text

    # IDTrack 0.2.0
    # graph homo_sapiens 48-115 format 7 digest 97663fd230269d95c19890b4c7a396d40cf382f5e2ee3e6366a300066c9a47a9
    # command idtrack vocab human pbmc3k/filtered_gene_bc_matrices/hg19 tokens.txt --card card.json
    # options {"dating": "written at Ensembl 74 (December 2013) or 75 (February 2014), GRCh37; by its gene ids, 32738 of 32738 identifiers found", "features": 32738, "from_release": "infer", "inference": true, "read_at": "74-75", "set_apart": 0, "ties": "none", "to_release": 113, "tokens": 20271, "vocabulary_dating": "written at Ensembl 110 (July 2023) to 113 (October 2024), GRCh38; by its gene ids, 20270 of 20271 identifiers found", "vocabulary_read_at": "110-113", "vocabulary_release": "infer"}
    # written 2026-12-02T18:09:04Z
    class	features	counts
    fed	18973	6,134,318
    fed_after_history	307	1,463
    dropped	13153	224,819
    zero_filled	226	29,479
    another_token	0	0
    tie	79	552
    tokens	20271	measured	19184

and ``card.json`` (its fields, the dating shortened to its range and sentence):

.. code-block:: json

    {
     "sha256": "37f29bf4e00a8d2b171345dba92df976f2a2336121cb6e7e65d213a73be4fcd7",
     "size": 20271,
     "dated": {
      "range": {
       "first": 110,
       "last": 113
      },
      "assembly": "GRCh38",
      "datable": true,
      "sentence": "written at Ensembl 110 (July 2023) to 113 (October 2024), GRCh38; by its gene ids, 20270 of 20271 identifiers found"
     },
     "fates": {
      "unchanged": 20251,
      "renamed": 0,
      "reassigned": 0,
      "replaced": 11,
      "split": 0,
      "merged": 9,
      "retired": 0,
      "none": 0
     },
     "two_tokens": [
      {
       "gene": "ENSG00000006194.12",
       "symbol": "ZNF263",
       "tokens": "ENSG00000006194;ENSG00000290183",
       "positions": "126;20224",
       "cause": "history"
      },
      {
       "gene": "ENSG00000107077.22",
       "symbol": "KDM4C",
       "tokens": "ENSG00000107077;ENSG00000293552",
       "positions": "3353;20269",
       "cause": "history"
      },
      {
       "gene": "ENSG00000162039.19",
       "symbol": "MEIOB",
       "tokens": "ENSG00000162039;ENSG00000289722",
       "positions": "10501;20205",
       "cause": "history"
      }
     ]
    }

Three genes have two tokens of Geneformer's dictionary each: two ids that Ensembl's history carries to one gene at 115.
Between the vocabulary's releases and 115, 11 tokens were replaced by another id and 9 merged; the vocabulary dates to
Ensembl 110 to 113, on one assembly.

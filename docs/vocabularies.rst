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

The examples use the released human graph of 116 (:doc:`installation`), the 2016 10x dataset ``pbmc3k`` of
:doc:`joining`, unpacked into ``pbmc3k/``, and, as the vocabulary, the gene ids of Geneformer's second token dictionary
(``https://huggingface.co/ctheodoris/Geneformer/resolve/main/geneformer/token_dictionary_gc104M.pkl``), written one per
line, in the dictionary's order, to ``tokens.txt`` by the example's first lines.

.. literalinclude:: examples/vocabularies/01_unpack.out
    :language: console


.. _vocabularies-map:

The map
-------

.. literalinclude:: examples/vocabularies/02_map.py
    :language: python

.. literalinclude:: examples/vocabularies/02_map.out
    :language: text

The tokens date to Ensembl 110 to 113, so the map's release is 113; the features of 2014 are read at 74 or 75. Most
features feed the token of their own id (``fed``); some feed a token only through history that another feature fills
by its id (``fed_after_history``); some feed a token that exact matching would leave empty although it was measured
(``zero_filled``); a feature that reaches several tokens feeds none under the default policy (``tie``); and a feature
whose gene has no token, or that has no gene at the vocabulary's release, reaches none (``dropped``). The last line
gives the tokens that receive a measured feature and the share of the matrix's molecules that reach a token. Mapping
converts both lists (:doc:`performance` gives the cost of a batch); applying the map is one product of sparse
matrices.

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

.. literalinclude:: examples/vocabularies/03_command_line.out
    :language: console

and ``card.json`` (its fields, the dating shortened to its range and sentence):

.. literalinclude:: examples/vocabularies/04_card.py
    :language: python

.. literalinclude:: examples/vocabularies/04_card.out
    :language: json

The genes that two tokens of Geneformer's dictionary reach are each two ids that Ensembl's history carries to one gene
(cause ``history``). Between the vocabulary's releases and the graph's snapshot release, some tokens were replaced by
another id or merged (``fates``); the vocabulary dates to Ensembl 110 to 113, on one assembly.

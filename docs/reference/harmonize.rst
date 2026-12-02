Harmonization
=============

.. automodule:: idtrack.harmonize
    :members:

.. autodata:: idtrack.harmonize.STATUSES

.. py:data:: TIE_RULES
    :module: idtrack.harmonize
    :type: dict[str, str]

    The rule that made a feature's answer a tie of several genes (the column ``tie`` of
    :py:func:`idtrack.harmonize.feature_table`, ``var["idtrack_tie"]``), rule to meaning: ``first_exception``,
    ``record``, ``content``, ``place``, ``shared_identifier``, ``readings``, ``range``, ``unstated``
    (:ref:`harmonization-ties`). Read from a result's rows of evidence by :py:func:`idtrack.harmonize.tie_rule`.

.. py:data:: TIE_OPTIONS
    :module: idtrack.harmonize
    :type: dict[str, str]

    The options that take one gene of a tie, each off by default, option to what it does:
    ``take_transcript_holder`` and ``take_nearest_successor`` (:ref:`harmonization-ties`;
    :py:func:`idtrack.harmonize.taken_gene`).

.. autoclass:: idtrack.harmonize.HarmonizeFeatures
    :members:

.. autofunction:: idtrack.harmonize.features.read_feature_names

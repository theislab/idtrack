Building graphs (for maintainers)
=================================

The build stack: how a graph is made from Ensembl's tables. A user needs none of it beyond
:py:meth:`idtrack.API.build`; it is documented for maintainers and for those who extend IDTrack.

How Ensembl's history is placed
-------------------------------

Ensembl records its id history (``stable_id_event``) in mapping sessions, each recorded with an old and a new release
(``mapping_session``). The build does not take these releases as they are recorded: an event from one id to another
belongs to the pair of consecutive releases at which the first exists in the first release and the second in the next,
and a session takes the pair that most of its events between two different ids fit. Where that is not the recorded
pair, the build corrects it and the graph's record lists the correction (``record.history["corrections"]``; Ensembl's
pig session 106 to 107 is recorded as 106 to 104, rhesus sessions over a gap such as 50 to 52 belong to 51 to 52).
A session with no event between two different ids keeps its recorded pair; where that is no pair of consecutive
releases of the graph, the pair that most of its version changes fit decides it (a version change is an id at one
release and its next version at the next; rat's session named releases 109 to 110 and recorded as 109 to 109 holds
only births, re-mappings of ids onto themselves and one version change). A session whose events fit no pair, or
fit several pairs equally without the recorded pair among them, stops the build with
:py:class:`idtrack.errors.HistoryValidationError`: the history cannot then be reconciled with the id tables
(:py:meth:`idtrack.build.GraphMaker.history`). The events of transcripts and translations whose stable id changes are
placed by the same rule, each form from its own id tables (:py:func:`idtrack.build.stored.placed_part_events`).

.. automodule:: idtrack.build

.. autoclass:: idtrack.build.GraphMaker
    :members:

.. autoclass:: idtrack.build.DatabaseManager
    :members:

.. autoclass:: idtrack.build.ExternalDatabases
    :members:

.. autoclass:: idtrack.build.VerifyOrganism
    :members:

.. automodule:: idtrack.build.externals
    :members:
    :exclude-members: ExternalDatabases

.. automodule:: idtrack.build.default_externals
    :members:

.. automodule:: idtrack.build.tables
    :members:

.. automodule:: idtrack.build.continuity
    :members:

.. automodule:: idtrack.build.stored
    :members:

.. automodule:: idtrack.build.authority
    :members:

.. automodule:: idtrack.build.assembly_chain
    :members:

.. automodule:: idtrack.build.ensembl_access
    :members:

.. automodule:: idtrack.build.mysql_dump
    :members:

.. automodule:: idtrack.build.species
    :members:
    :exclude-members: VerifyOrganism

.. automodule:: idtrack.build.database_manager
    :members:
    :exclude-members: DatabaseManager

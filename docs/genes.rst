.. _genes:

======================
A Gene Id's Whole Life
======================

:py:meth:`idtrack.API.gene_page` answers the first question of history travel, what happened to this gene id, for the
id as a whole, over every release of the graph: a :py:class:`idtrack.results.GeneLife`. It reads only what the graph
stores of the id, its versions and their events, and chooses nothing.

- ``active`` and ``retired``: the releases that list some version of the id, and the first release that lists it no
  longer (``None`` while the graph's last release lists it).
- ``versions``: every version, each a :py:class:`idtrack.results.GeneVersion` with the releases that list it, those at
  which it lies outside the reference sequence (a patch, a haplotype, an LRG record) and its places, each read on the
  assembly that serves the release.
- ``names``: every name other databases attach to the gene itself, per version, database and releases (one
  :py:class:`idtrack.results.NameMatch` each, as :py:meth:`idtrack.API.names_of` gives them: at the releases at which
  the version lies on the reference sequence).
- ``within``, ``before`` and ``after``: the events of Ensembl's gene id history (:doc:`concepts`) between the id's own
  versions (a new version, or a scored re-mapping of a version to itself), from another gene id into one of its
  versions, and from one of its versions to another gene id, in the order of releases.

The call takes a gene id with or without its version, and answers for the id either way; a version the graph does not
hold raises :py:class:`idtrack.errors.UnknownVersionError`. A name is not a gene id: :py:meth:`idtrack.API.genes_named`
gives the genes a name names, per database and release, and a conversion reads it at a release.

The example opens the human graph of the local repository by its name (:doc:`installation`). Its output is read
from Ensembl's releases 61 to 76 alone, so it is the same in every human graph that holds them, and a test of the
package holds it on Ensembl's own tables of these genes.


.. _genes-example:

An example
----------

ENSG00000255800, the olfactory receptor OR13C5 of the GRCh37 releases:

.. code-block:: python

    from idtrack import API

    api = API.open("human")
    life = api.gene_page("ENSG00000255800")
    print(life.active, life.retired)
    for version in life.versions:
        print(version.gene, version.active, [(p.assembly, p.region, p.start, p.end) for p in version.places])
    print(sorted({(n.database, n.name) for n in life.names if not n.synonym}))
    for step in life.before + life.after:
        print(step.source, "->", step.target, step.old_release, step.new_release, step.weight, step.reason, step.places)

.. code-block:: text

    ((62, 75),) 76
    ENSG00000255800.1 ((62, 75),) [(37, '9', 107360650, 107361788)]
    [('EntrezGene', '138799'), ('HGNC Symbol', 'OR13C5'), ('Havana gene', 'OTTHUMG00000020408'), ('NCBI gene (formerly Entrezgene)', 'OR13C5'), ('UniProtKB Gene Name', 'OR13C5')]
    ENSG00000179074.1 -> ENSG00000255800.1 61 62 0.908397 split_and_merge places_apart
    ENSG00000204245.1 -> ENSG00000255800.1 61 62 0.913168 split_and_merge places_overlap
    ENSG00000255800.1 -> ENSG00000276119.1 75 76 0.913168 split_and_merge places_apart
    ENSG00000255800.1 -> ENSG00000277556.1 75 76 0.920105 split_and_merge places_overlap

The id has one version, listed at 62 to 75 on chromosome 9 of GRCh37 (assembly 37), and no release lists it from 76
on. It came from two ids at 61 to 62 and passed to two ids at 75 to 76, the change to GRCh38: each event is a split
(its earlier id passed to another id too) and a merge (another id passed to its later id too), with Ensembl's score,
and ``places`` says where the later gene lies relative to the earlier one. :py:meth:`idtrack.API.gene_page` of
ENSG00000277556 and of ENSG00000276119 continues the story forward (OR13C5 and OR13C2 at 115).


.. _genes-and-conversions:

The links and a conversion's path
---------------------------------

Every link of ``within``, ``before`` and ``after`` is a :py:class:`idtrack.results.PathStep` of kind ``history`` or
``self_loop``, written from the event's earlier version (``source``) to its later one (``target``), with the fields an
explained path gives its history steps (:ref:`concept-explained-path`): the two releases of the event and the
assemblies that serve them, Ensembl's score (``weight``; ``None`` where Ensembl measured none), ``splits`` and
``merges`` (the other ids of the event's fork and merge groups), ``reason`` and ``places``. A conversion with
``explain=True`` that walks an event holds the same step: the explained path of ``api.convert("ENSG00000255800",
from_release=75, explain=True)`` holds the two links of 75 to 76 above. One count differs: where Ensembl re-mapped a
side of the event to itself at the same release step (another id passed into a gene that went on under its own id),
the page counts that id in the event's group, a merge, and the explained path counts only other ids, a replacement
(14 of the 15,217 links between two ids of the human graph of 115, none of the other organisms).

The page is Ensembl's gene record of one id, every event shown; a conversion reads more and decides. It walks these
links from the release read to the target release and, where they reach several genes or none, reads the transcripts
the gene holds, its place and the records of other databases (:doc:`concepts`), and says what decided
(``decided_by``) beside what the record alone gives (``record_answer``). A link that a conversion refuses (an event
between a gene of the mitochondrial genome and a gene of a nuclear sequence: ``result.path.refused``) is on the page
as Ensembl recorded it.

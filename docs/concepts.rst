.. _concepts:

===================
How IDTrack Answers
===================

This page says what an answer of :py:meth:`idtrack.API.convert` means, how it was found, and when it can be wrong.
A call answers one of two questions: without a release, *what does this label denote?*; with a release, a range or
``"infer"``, *what became of what that release called so?* (:ref:`reading-two-questions`). Each term is defined once,
here, and the other pages link to it. The outputs on this page are written by running its examples on the graphs of
Ensembl 116. How the typed string is read before any of this
happens is on its own page, :doc:`reading`; the cases in which the rules below give a wrong or a missing answer,
with how often they occur, are in :doc:`limitations`.


.. _concept-graph:

The graph
---------

A **graph** holds the identifier history of one organism, built once from Ensembl's own tables (:doc:`performance`
says how long that takes) and then loaded from its file. Its nodes are identifiers: Ensembl gene, transcript and
translation ids with their versions, and the ids and names of the **external databases** the graph holds (HGNC and
NCBI symbols, RefSeq and UniProt accessions, NCBI gene ids, ...: :doc:`databases`). Its edges are of two kinds:

* **history**: Ensembl's id history (its ``mapping_session`` and ``stable_id_event`` tables): an id that continues
  with a new version, is replaced, split or merged between two releases, with Ensembl's mapping score of the event;
* **cross references**: at a release, an Ensembl gene (or one of its transcripts or translations) carries an id of an
  external database. Every such edge holds for the releases at which Ensembl's tables give it.

Besides the identifiers, the graph holds where every gene version lies (assembly, sequence region, first and last
base, strand: :py:meth:`idtrack.TheGraph.places`), Ensembl's display name of every gene at every release, and the
version that each cross reference attached to an accession. Loading a graph needs no table and no network.

.. code-block:: text

    a sketch (ids shortened):

    release:        100                    105                    110                    115
    history:   ENSG_A.1 ──new version──▶ ENSG_A.2 ──────split──────▶ ENSG_B.1 ─────────▶ ENSG_B.1
                                                        └───split──────▶ ENSG_C.1 ─────────▶ ENSG_C.3
    cross refs:   │                         │                             │
               "OLD1" (HGNC Symbol)    "OLD1" (HGNC Symbol)          "NEW1" (HGNC Symbol)

    convert("OLD1", from_release=100) reads OLD1 at 100 (entry gene ENSG_A), follows the history to 115 and
    reaches the two genes that descend from it there, ENSG_B.1 and ENSG_C.3: the best answer is the tie of both,
    each with its place against the old gene's and its share of the old gene's transcripts (below).

A graph is fixed by four things, and the same graph gives the same answer to the same call in every run:

* the **organism** (:doc:`organisms`);
* the **snapshot release**: the last Ensembl release the graph holds (``snapshot_release``: 116 in these pages). A
  graph knows nothing after it;
* the **window**: every release from the organism's first release in IDTrack (48 for most organisms, 52 for gorilla,
  56 for pig and marmoset, 91 for cynomolgus) to the snapshot release (:py:meth:`idtrack.API.releases`). A conversion goes from any
  release of the window to any release of the window, so a graph of release 116 also converts to release 93;
* the **externals configuration**: the YAML file that selects the external databases (:doc:`databases`). Every
  organism ships one, so a graph is built without writing any.

The graph file is named after the organism, the primary assembly and the window
(``graph_homo_sapiens_assembly38_min48_max116.npz``) and records what it is and what built it
(:py:meth:`idtrack.API.describe`); graphs of several organisms and snapshot releases live side by side in one
**local repository**, the folder of downloaded tables and graph files.


.. _concept-releases-assemblies:

Releases and assemblies
-----------------------

The **starting release** is the release an identifier is read at (``from_release``; how it is chosen when not given:
:ref:`reading-starting-release`). The **target release** is the release the answer is given at (``to_release``,
default the snapshot release). Between them, the conversion follows the identifier's history.

An organism's genome assemblies follow one another (human NCBI36, GRCh37, GRCh38; :doc:`organisms` lists each
organism's). At every release one assembly **serves** the release: the assembly Ensembl maintained then (human GRCh38
from release 76). An identifier exists at a release only on the assembly that serves it; human GRCh37, which Ensembl
still lists beside GRCh38 with its annotation of release 75, is in the human graph as identifiers to convert *from*,
not as a second present. An identifier of an earlier assembly converts to the gene of the assembly that serves the
target release, through Ensembl's history across the assembly change.


.. _concept-history:

History travel and Ensembl's scores
-----------------------------------

From the gene an identifier names at the starting release (its **entry gene**), the search follows Ensembl's history
forward or backward to the target release. Each history step is a **version event** of Ensembl:

.. list-table::
    :header-rows: 1
    :widths: 22 78

    * - Event (``PathStep.reason``)
      - What Ensembl recorded
    * - ``new_version``
      - The id continues with a new version (the gene's model changed).
    * - ``replaced``
      - The id was replaced by another id.
    * - ``split``, ``merge``, ``split_and_merge``
      - One id became several, several became one, or both at one release.
    * - ``self_loop``
      - Ensembl mapped the gene to itself again, with a score.

Each event carries Ensembl's **mapping score** (0 to 1: how much of the old gene the new one keeps). Ensembl writes 0
where it measured nothing between two ids; such a step has no score (``PathStep.weight`` is ``None``). A **fork** is
the set of events of one old id at one release (walking back in time, of one new id: a merge read backward) that name
more than one new id. Ensembl's score chooses no gene (below, rule E): it is compared only between the branches of one
fork, never multiplied along a path, and orders the genes of a tie, the branch of the higher score at each fork first
(a branch without a score after every scored one). The rows of the record (``result.evidence``) give each event with
its score and, where it is one, its fork.

Every event of one gene id, before, between and after its own versions, is listed by :py:meth:`idtrack.API.gene_page`
(:doc:`genes`). The genes of the target release that Ensembl's gene-level events reach from the genes read, and the
gene's own id where it is listed there, are the **record's answer** (``result.record_answer``): what Ensembl's gene record alone
gives, every event taken. It is stated beside every answer where a gene was read (empty where the record reaches no
gene), whatever decided the answer.

One kind of step counts for nothing in the decision: a step between a gene of the mitochondrial genome and a gene of a
nuclear sequence is no lineage (at three assembly changes Ensembl gave the ids of mitochondrial genes to nuclear genes:
rhesus ``MT-ND1`` of release 97 led to an unnamed gene of chromosome 8). A gene the record reaches only across such a
step, or a version of the id read on the other side of it, stays in the record's answer and in the rows of evidence,
whose ``votes`` is ``False``, and the note ``mitochondrial_genome`` says so; a transcript held across the two genomes
gives no vote either. The two sides of such a step are two genes, which no bridge joins (the explained path lists
such a bridge among ``result.path.refused`` with ``reason == "mitochondrial_genome"``). Human ENSG00000198744 read at
55, on a chromosome, was at 53 a gene of the mitochondrial genome: read at 55 and asked at 53, it has the gene in its
``record_answer`` and no answer:

.. literalinclude:: examples/concepts/01_mitochondrial.py
    :language: python

.. literalinclude:: examples/concepts/01_mitochondrial.out
    :language: text


.. _concept-content:

The content of a gene
---------------------

A gene is a bundle of transcripts, each with a stable id of its own that Ensembl keeps while it keeps the
transcript's model. Every transcript the gene read holds at the release read is **carried** to the target release by
its own record: by its own stable id where that id is listed at the target release, else by its own recorded events
(the transcript-level events whose stable id changes, followed until they reach ids listed there); a transcript that
neither carries is stood for by its translation, carried the same way, never counted beside it. The gene that holds
it **at the target release** is read, never the first gene met on the way: a transcript that sat under a host gene
for some releases and then under a gene of its own arrives at that gene. Each transcript votes once, for the gene that
holds the one id its record leads to; where its record leads to several ids (a fork in a part's record) or that id
has several holders, every gene reached is a candidate and the transcript votes for none. The **content** names the
gene or genes with the most votes (``Candidate.content`` gives the share, ``(7, 8)``: 7 of the 8 transcripts the gene
read had); no threshold, no weight. Both directions read the same way.

Where Ensembl's gene record names no gene at the target release, the content answers
(``result.decided_by == "content"``, or ``"tie"`` where it names several genes; rule A, below), except through a holder
of another stable id that lies apart from the gene read where the two places are compared (``place_class`` is
``apart``: on one assembly, or through Ensembl's mapping, the two genes share no base; genes on different sequence
regions are compared only where both lie on the reference sequence, and a gene on a patch or a haplotype only on its
own region): a transcript id found under another gene elsewhere in the genome was reused or moved, so that holder's
row does not vote and the statements below answer, or none. The gene read's own stable id, at whatever version, holds
its transcripts wherever it lies. Human
``convert("ENSG00000199004", from_release=84)``, a microRNA gene whose last release is 84 and whose one transcript
VMP1, its host gene, held at 85 to 87 and ENSG00000284190 holds from 88, answers ENSG00000284190 (1 of 1), not VMP1.
Content is Ensembl's own record at the level of the transcript, so ``inference=False`` reads it too.

.. literalinclude:: examples/concepts/02_content.py
    :language: python

.. literalinclude:: examples/concepts/02_content.out
    :language: text


.. _concept-bridges:

Bridges and their checks
------------------------

Where no kind of statement names a gene at the target release (a gene retired without a successor whose transcripts,
place and records no gene holds there), the search may pass from that gene to another through an identifier the two genes carried one after the other: a **bridge**
(the explained path shows each as two steps of the kind ``shared_identifier``; :py:attr:`idtrack.settings.SearchSettings.bridge_limit`, 2 by default, bounds them
per path; ``inference=False`` turns them off). No record of Ensembl states a bridge: it is IDTrack's inference that
one gene became the other, so it is taken only where the identifier is evidence of that:

.. list-table::
    :header-rows: 1
    :widths: 28 72

    * - Check (the rule in ``SharedIdentifierCheck.through``)
      - A bridge is taken or refused because
    * - ``places_overlap`` (taken)
      - The two genes overlap on one assembly (same sequence region and strand), or, across an assembly change for
        which Ensembl publishes a mapping of the two assemblies (human, mouse, pig Sscrofa9 to Sscrofa10.2), the
        earlier place carried onto the later assembly overlaps the later gene.
    * - ``never_shared`` (taken)
      - The places cannot be compared (an assembly change without a published mapping), and no release gave the id
        to both genes: the id left one gene for the other.
    * - ``outside_reference`` (taken)
      - A copy on a patch, haplotype or LRG record carried the id together with the other gene at one release, and
        at every such release the genes that carried it are one gene.
    * - ``synonym`` (refused)
      - A synonym names other genes too often to stand for one.
    * - ``places_apart`` (refused)
      - The two genes do not overlap, or the published mapping puts the earlier gene elsewhere, or, across a change
        without a mapping, they lie on chromosomes of different names (an organism's assemblies name its chromosomes
        alike, by its karyotype).
    * - ``copy_id_of_several_genes``, ``copy_id_elsewhere`` (refused)
      - The id of a copy names several genes at that release (a family label, a shared alias), or came to the other
        gene only at another time.
    * - ``mitochondrial_genome`` (refused)
      - The two genes are the two sides of a refused mitochondrial step (above).
    * - ``shared_at_one_release`` (refused)
      - The graph holds no place of a gene (a graph made in memory) and both genes carried the id at one release.

Identifiers of databases that name a family or a clone, not a gene (Rfam's accessions, the clone-based names:
:py:data:`idtrack.settings.NON_BRIDGING_DATABASES`), an external identifier that Ensembl attaches to more genes at one
release than :py:attr:`idtrack.settings.GraphSettings.hyperconnective_threshold` (5 by default), and a label that
named more genes than that over its releases are never bridges (:py:attr:`idtrack.graph.TheGraph.hyperconnective_nodes`). ``result.path.shared_identifiers`` lists
every bridge the search considered, taken or refused, with its rule (:py:class:`idtrack.results.SharedIdentifierCheck`), also
when nothing was found. How often a bridge decides an answer, and why its answer is a plausible successor rather
than a proven one: :doc:`limitations`.


.. _concept-places:

Places, and copies of genes
---------------------------

A gene's **place** is its sequence region, bases and strand on an assembly at the releases it lies there
(:py:class:`idtrack.graph.Place`; ``Place.kind`` says whether the region is a chromosome, the mitochondrial genome or a
scaffold, read from Ensembl's sequence regions). Places decide bridges (above) and how many genes an identifier names
(:py:meth:`idtrack.TheGraph.count_genes`: the successive stable ids of one locus are one gene; two ids that live at
one release are two genes unless their places overlap; :py:mod:`idtrack.graph.genes`).

Some genes are **copies** of a gene of the reference sequence, with stable ids of their own: genes on alternative loci
(haplotypes) and assembly patches (human; mouse GRCm38), LRG records (human), and, from release 110, the Y copy of a
gene of a pseudoautosomal region. Three rules set them apart, and nothing else decides in them. A gene outside the
reference sequence (Ensembl's mark of a patch, an alternative locus or an LRG record, and the Y copy at the place of its
gene on X) stands apart whenever the statements about the identifier (below) name a gene of the reference sequence: it
is no candidate and is listed in ``result.alternative_locus_genes``. The gene read's own id is never set apart, at any
release: for a gene id, that gene; for a transcript or translation id, the gene it is read as. Where the statements name
only genes outside the reference sequence, they speak with them, and the note ``outside_reference`` says so. An LRG
record's ids answer the gene the record describes (the match prefixed ``lrg:``, the record listed apart). A
pseudoautosomal gene's name answers its X copy, the Y copy listed apart (the regions are GRC's,
:py:data:`idtrack.organisms.PSEUDOAUTOSOMAL_REGIONS`).

A queried Ensembl gene id that exists at the target release is **its own answer**: its own version comes first, is never
set apart as a copy, and is the best answer whatever else its history reaches.


.. _concept-ranking:

How an answer is decided
------------------------

For each gene read, IDTrack reads at the target release the **kinds of statement** that name a gene, each as **rows of
evidence** a program can check (``result.evidence``, :py:class:`idtrack.results.EvidenceRow`): three kinds, and, where
none of them names one, a fourth, a link through a shared identifier (:ref:`concept-bridges`). Beside them travel the
keys, rows that name no gene and are no kind of statement (:py:data:`idtrack.results.STATEMENTS` lists them with the
kinds, and :py:data:`idtrack.results.ORIGINS` with the attachment of another database's record, but they decide
nothing and count in no agreement):

- the **record**: the genes Ensembl's gene-level events reach, and the gene's own id where it is listed at the target
  release (:ref:`above <concept-history>`; ``result.record_answer``); where the own id is listed, it is the record's
  answer and the branches that left it are candidates beside it;
- the **content**: the genes that hold the most of the gene read's transcripts there (:ref:`below <concept-content>`);
- the **place**: the gene at the identical place (one assembly, or carried by Ensembl's mapping of the assemblies; one
  sequence region and strand, the same first and last base);
- the **keys**: the records of other databases that the gene read held (a naming committee's record, the NCBI gene, a
  protein or transcript entry, a family's accession) and that a gene another kind names holds at the target release.
  These records travel with an answer as rows of evidence (``record_key``) on those genes, with their databases, and
  decide nothing: they name no gene, never vote, mark no answer ``contested``, separate nothing and count in no
  agreement. Where such records alone name a gene, judged by sequence,
  those of every database but Ensembl's clone-based names are right for 90 to 100 % of the judged ids and the
  clone-based names (``Clone_based_ensembl_gene``) for 7 to 29 %; a family's record (Rfam) is held by many genes at
  once (the benchmark repository's experiment ``contests``, ``tables/keys_by_database.tsv``).

The rules, in this order (:py:mod:`idtrack.engine.decide`):

.. list-table::
    :header-rows: 1
    :widths: 18 82

    * - Rule
      - What it does
    * - A, first to speak
      - The answer comes from the first kind that names a gene, in the order record, content, place (the keys name
        none, above); where none does, a link through a shared identifier, the last kind.
    * - B, a tie of the first kind's genes
      - Where the kind that spoke first names several genes (the record's successors of a split, the holders of the
        content in equal shares, or the genes a shared identifier reaches), the answer is a tie of them. Each carries, as rows of evidence that do not
        decide, whether it lies at the old gene's nearest place (identical, each covering half of the other, any
        overlap: :py:data:`idtrack.results.PLACE_CLASSES`) and how many of the old gene's transcripts it holds;
        Ensembl's score orders the listing and chooses nothing. No statement separates recorded successors: which
        successor is "the" gene depends on the notion a judge holds (where it lies, which copy a nomenclature
        committee pairs it with, which holds the transcripts), and the answer shows each. Measured in the benchmark
        repository's experiment ``contests``, no separator of recorded successors (the nearest place, the content or
        the records of other databases) holds on an organism the rules were not developed on, and the
        records of other databases do not replace a shared identifier as the last kind.
    * - C, dissent
      - A kind below the one that spoke first that names only other genes changes nothing; the answer is
        ``contested`` and the note ``contested`` names the kind and its genes. One exception holds, and holds exactly:
        the content reads the places of its holders (a holder of another id that lies apart gives no vote, above), so
        where places are missing or cannot be compared the content is the one in which every holder votes.
    * - D, stated exceptions
      - Where the id read is still listed at the target, a release was given, and one other gene holds strictly more of
        the transcripts it had at that release (counted as the content counts them, by the transcripts that vote, so that
        a holder of another id that lies apart from the gene read, a holder across the mitochondrial genome and a nuclear
        sequence, and a copy outside the reference sequence that is set apart count none), within one assembly the answer is a tie of the id and that gene (the id
        first; Ensembl's record names the id), and across a change of assembly the id stands; the note
        ``id_kept_content_moved`` says so. Where, with a release given and within one assembly, the record's one gene
        is another id and one other gene holds strictly more of the transcripts, the record's gene stands with the note
        ``record_contradicted``. Where another gene lies at the gene read's
        identical place, the record's gene stands, ``contested``, and that gene is listed beside it
        (``gene_at_old_place``).
    * - E, the score
      - Ensembl's score orders the genes of a tie and chooses nothing: the id read first where the first exception
        makes the tie, then the genes reached through the branch of the highest score at every fork on their way, then
        by id.
    * - F, parts
      - Where the record, the content and the identical place name no gene, a gene of the target release that covers
        at least half of the gene read's place, and whose place the gene read covers at least half of, is a candidate
        with a row ``part`` that does not vote (with inference): never the answer by that fact. Beside an answer of a
        statement no part is listed, nor a gene that shares only a few bases (a host, a neighbour on the strand):
        there the nearest class among the genes named is the evidence.
    * - G, identity
      - Asked for the release read, the answer is that release's own table (``decided_by == "same_release"``).
    * - H, direction
      - Towards an earlier release the same rules read the same events from their new side (a merge read backward is
        a fork).
    * - I, no release
      - An identifier given without a release is read as the target release holds it, where it labels itself; the
        exception of rule D needs a release given. A release counts as given where the identifier is read there: one
        the graph does not hold it at is set aside (``read_at_fallback``) and counts as none, for the decision and the
        notes alike.
    * - J, silence
      - Where no kind names a gene, the last kind is asked: a link through an identifier two genes carried
        (:ref:`below <concept-bridges>`); where it too is silent, the result is ``unresolved``.
    * - K, inference off
      - ``inference=False`` asks the record and the content only: every row is then a row of Ensembl's tables.

Rule D counts the transcripts as the content counts them. Mouse ENSMUSG00000067562 read at 48 answers itself without
the note: its one transcript of release 48 is held at the target release by ENSMUSG00000067561, which lies apart from
it, and that row of evidence does not vote:

.. literalinclude:: examples/concepts/08_votes.py
    :language: python

.. literalinclude:: examples/concepts/08_votes.out
    :language: text

A row does not say why it does not vote: the reason is one of the rules above, read from the row's events (an event
of a fork) or from the two genes' places, as here. A gene that only rows that do not vote name is still a candidate:
its ``links`` are empty and its ``route`` is ``None``, its ``path`` holds the steps to the gene read alone, it is never
part of the best answer, and ``result.evidence_of(gene)`` gives its rows. Human ``XM_001719071``:

.. literalinclude:: examples/concepts/09_no_links.py
    :language: python

.. literalinclude:: examples/concepts/09_no_links.out
    :language: text

Each choice between two readings that a measured comparison may change is a constant of
:py:mod:`idtrack.engine.defaults`, at its default above. A result says what decided it (``result.decided_by``, a key
of :py:data:`idtrack.results.DECIDED_BY`: ``same_release``, a kind of statement, ``shared_identifier`` or ``tie``),
what the record alone gives (``result.record_answer``, beside every answer, so that an answer that departs from the
record never does so silently), and how many independent **origins** agree on it (``result.agreement``, with
``result.origins_for`` and ``result.origins_against``: Ensembl's mapping behind the record and the content, the
coordinates behind the place, the attachment of another database's record behind a shared identifier;
``corroborated`` where two or three are for and none against, ``single`` where one is, ``contested`` where one that
speaks names only other genes). A candidate's ``content`` gives its share of the transcripts (``(7, 8)``), its
``links`` the kinds of evidence that name its gene and vote (empty for a candidate that only rows that do not vote
name) and its ``route`` the strongest of them; ``result.fork`` says
whether an event of the answer's rows belongs to a fork. The **class** of an answer, ``result.answer_class``, is the
label ``"<decided_by>/<agreement>/<assembly relation>/<fork|no_fork>"`` (``place/single/same/fork``), a function of
the rows; ``api.verify_evidence(result)`` finds every row again in the graph's stored tables by the look-ups of each
kind, not by the engine, and decides the answer again from the rows by the rules above (its genes and
``decided_by``), with its agreement, fork and class (:py:func:`idtrack.engine.evidence.verify`, which says what no row
holds and is not checked again).

Among several genes an identifier is read as at the starting release, the reading takes, of those for which a kind of
statement names a gene at the target release, Ensembl's display name of a gene there first
(``Candidate.display_rank``), then the gene that more databases attach the identifier to, then the gene whose answer
the stronger kind of statement gives; what remains equal is a tie of their answers. Rhesus ``ATP6V0C`` at 69 is
ENSMMUG00000019094, which Ensembl displays so, and not ENSMMUG00000005679, which NCBI and UniProt name with it; to
116, where ENSMMUG00000019094 has no successor, the reading is ENSMMUG00000005679:

.. literalinclude:: examples/concepts/03_display_name.py
    :language: python

.. literalinclude:: examples/concepts/03_display_name.out
    :language: text

With ``to_database`` the answer is first a gene, and a target is an id that the database attaches at the target
release to a gene of that answer. Where no gene of the answer has one, the result is the genes themselves
(``status == "no_target"``), never an id of another gene: pig ``PSME1`` is ENSSSCG00000002006 (its display name),
which has no VGNC symbol, so ``convert("PSME1", to_database="VGNC Symbol")`` answers that gene, not ``DCAF11``, the
symbol of another gene that UniProt names PSME1 (an example below). The database asked for does not change the decision: where some
genes of the answer have an id and others do not, the targets are those ids, while ``result.genes``,
``decided_by``, ``tie``, the agreement, the rows of evidence and the notes stay those of the genes, and the note
``answer_gene_without_id`` names the genes without one (``result.answer_genes`` holds every gene of the answer, and
``result.genes_read`` the genes read it rests on, whose rows the agreement, the check of the result and the notes all
read).

.. literalinclude:: examples/concepts/04_no_target.py
    :language: python

.. literalinclude:: examples/concepts/04_no_target.out
    :language: text


.. _concept-ties:

The best answer and ties
------------------------

When the answer holds more than one (gene, target) pair, the result is a **tie** (``result.tie`` is true,
``status == "tie"``): IDTrack returns a tie rather than a guess. Several ids of one gene in ``to_database`` (two
RefSeq accessions) are a tie too: one gene, several targets. A tie is judged among the genes whatever database is
asked for: a gene without an id there stays among the tie's genes (``result.genes``) and gives no target
(``result.no_target_genes``, the note ``answer_gene_without_id``). ``result.view("all")`` lists
every gene a statement names, the answer first.

The cases, on the mouse graph of 116 (``convert_many`` returns, for each, what ``convert`` returns; the harmonizer's
columns are those of :doc:`harmonization`; the conversions are those of the example below the table):

.. list-table::
    :header-rows: 1
    :widths: 18 20 32 30

    * - Case
      - Identifier
      - ``convert`` and ``convert_many``
      - Harmonizer (``to_database="MGI Symbol"``)
    * - One gene
      - ``Trp53``
      - ``converted``: one gene
      - ``converted``
    * - One gene, several ids in the final database
      - ``Trp53``, ``to_database="RefSeq_mRNA"``
      - ``tie``: two RefSeq accessions of one gene
      - ``converted`` (``to_database="RefSeq_mRNA"``): the first id as the gene's name, the other in
        ``<final database>_alternatives``
    * - A split
      - ``ENSMUSG00000001417``
      - ``tie`` of the two genes Ensembl's record names; where each lies and how many of the old gene's transcripts
        it holds are rows of evidence that decide nothing
      - ``tie`` in ``conversion_report()``, ``unconverted_tie`` in ``var``, with ``idtrack_tie`` ``record``
    * - A merge
      - ``ENSMUSG00000021874`` and ``ENSMUSG00000090104``
      - each ``converted`` to the one gene
      - two features of one dataset on one gene: ``merge="flag"`` keeps ``ENSMUSG00000090104`` (it names the gene)
        as the gene's feature and flags the other ``unconverted_merge_partner``; ``merge="sum"`` makes one feature,
        ``merged``

.. literalinclude:: examples/concepts/05_ties.py
    :language: python

.. literalinclude:: examples/concepts/05_ties.out
    :language: text

``result.view("best")`` and ``result.view("all")`` are two views of one conversion; ``result.targets("best")`` (the
default) and ``result.targets("all")`` their target ids. In ``"all"`` the genes of the best answer lead and the others
follow, the targets of one gene together.

In a count matrix, a feature whose answer is a tie stays unconverted (``unconverted_tie``): its counts are not given to
any one gene of the tie. Two options of the harmonizer, off by default, each take one gene of one kind of tie by a
written rule (:ref:`harmonization-ties`).


.. _concept-statuses:

Statuses and notes
------------------

Every result has one ``status``: what came back (:py:data:`idtrack.results.STATUSES`). What a reader should weigh is in
its ``notes`` (``result.notes``, :py:class:`idtrack.results.Note` objects: a ``code`` of
:py:data:`idtrack.results.NOTE_CODES`, a ``tone``, ``warning`` or ``fact``, and a sentence). A result without a target,
or with a caveat, has the notes of its status first, in this order: why there is no target, that the identifier was
read at another release, that a version was not judged (``result.note_codes()`` gives their codes;
``result.notes[0].text`` the sentence of the first), then its warnings, then its facts. Each sentence names the row's
own identifiers, genes and releases; ``result.change`` says in one word what became of the identifier between the
release it was read at and the target. :doc:`notes` gives every code with an example; the words of every output, with
their meanings, are in the :doc:`glossary`.

.. list-table::
    :header-rows: 1
    :widths: 17 23 35 25

    * - ``status``
      - note
      - Means
      - What to do
    * - ``converted``
      - none (or a caveat below)
      - One gene at the target release; its targets.
      -
    * - ``tie``
      - none (or a caveat below)
      - Several genes equal in all evidence, or several ids of one gene in the database asked (:ref:`concept-ties`).
      - Give ``from_release`` or ``from_database`` where you know them; else keep the tie.
    * - ``no_target``
      - ``no_id_in_final_database``
      - The genes reached have no id in the database asked (``to_database``); the targets are the genes themselves.
      - Use the gene ids, or another database.
    * - ``not_found``
      - ``not_in_graph``
      - The string is no identifier of this graph at any release (unknown, or of a database the graph does not
        hold).
      - Check the spelling and :doc:`reading`; see whether the database is held (:doc:`databases`).

    * - ``unknown_version``
      - ``unknown_version``
      - An Ensembl id or accession with a version the graph does not hold; ``result.known_versions`` lists those
        it does.
      - Correct the version, or convert the id without it.
    * - ``unresolved``
      - ``not_an_id_of_database``
      - With ``from_database``: the string is an Ensembl id, not an id of the database named.
      - Drop ``from_database`` for Ensembl ids.
    * - ``unresolved``
      - ``never_active``
      - An Ensembl id whose versions are never active on an assembly that serves a release of the graph.
      - Check the id and its assembly (:ref:`concept-releases-assemblies`).
    * - ``unresolved``
      - ``no_gene_at_start``
      - At the release read, the identifier is attached to no gene.
      - Give the release your table was made with.
    * - ``unresolved``
      - ``no_path_to_target``
      - Neither Ensembl's history nor an inferred link allowed (a bridge) leads to a gene at the target release: a
        retired id.
      - ``result.path.shared_identifiers`` with ``explain=True`` shows what was considered;
        :py:meth:`idtrack.API.gene_page` shows every event and version of the gene id (:doc:`genes`).
    * - ``error``
      - ``error``
      - In a batch: this item raised (an empty string, a missing value, a search past its budget); ``result.error``
        has its type and message. A search past its budget is ``SearchBudgetExceededError`` (no fault: the search
        was stopped at its budget of states, at the same state on every machine); a missing value or an item
        refused is an input error (``result.error.input_error``); any other type is a fault of the package.
      - Correct the item, or give a search past its budget a larger ``budget_states``; a single call raises the
        error instead.
    * - (any with targets)
      - ``read_at_another_release``
      - The graph does not hold the identifier at the ``from_release`` given; it was read where it does
        (``read_at`` says where; ``read_at_fallback`` is true), so the answer can be another gene than the one it
        meant at the release given.
      - Check the release you gave.
    * - (any)
      - ``version_not_judged``
      - The version written after an accession was not judged (its database's number counts edits of the record,
        not of the sequence: :ref:`reading-accession-versions`).
      - Nothing; the accession was read without it.

"Not found", "unresolved" and "no target" are three different answers: the string means nothing in the graph; it
means something that has no gene at the target release; it has a gene, but not an id in the database asked for.

A batch (:py:meth:`idtrack.API.convert_many`) is a :py:class:`idtrack.results.ConversionTable`: a sequence of
results with the provenance of the call (the version of IDTrack, the graph's content digest, the options), whose
``summary()`` counts the results by status, route, change and note:

.. literalinclude:: examples/concepts/06_summary.py
    :language: python

.. literalinclude:: examples/concepts/06_summary.out
    :language: text

The same outcome is counted by the harmonizer with these words:

.. list-table::
    :header-rows: 1
    :widths: 28 36 36

    * - ``result.status``
      - Harmonizer ``conversion_report()["status"]``
      - Harmonizer ``var["idtrack_status"]``
    * - ``converted`` (one target)
      - ``converted``, or ``converted_no_final_id`` (no name in the database of the output names)
      - ``converted``, ``converted_no_final_id``, ``merged``, ``merged_no_final_id``, ``unconverted_merge_partner``
    * - ``tie`` (several genes, or several ids of one gene)
      - ``tie`` (several genes), ``converted`` (one gene, or a gene an option took of a tie)
      - ``unconverted_tie``; ``converted`` and the others of the row above (one gene)
    * - ``no_target``
      - ``converted_no_final_id`` (one gene) or ``tie`` (several genes)
      - ``converted_no_final_id``, ``merged_no_final_id``, ``unconverted_tie``
    * - ``not_found``, ``unknown_version``
      - ``not_in_graph``
      - ``unconverted_not_in_graph``
    * - ``unresolved``
      - ``unresolved``
      - ``unconverted_unresolved``
    * - ``error``
      - ``missing_value`` or ``error``
      - ``unconverted_missing_value``, ``unconverted_error``
    * - any, with ``read_at_another_release``
      - its status; ``reason`` names the release read
      - its status; ``idtrack_reason`` names the release read

:doc:`harmonization` explains the harmonizer's columns.


.. _concept-explained-path:

The explained path
------------------

``convert(..., explain=True)`` adds ``result.path``, an :py:class:`idtrack.results.ExplainedPath`: one graph per
conversion with every node once (:py:class:`idtrack.results.PathNode`: kind, label, databases, active releases, the
assemblies that serve them, and for a gene its places) and every step once (:py:class:`idtrack.results.PathStep`: its
kind, ``entry``, ``history``, ``self_loop``, ``shared_identifier`` (either side of a bridge), ``final`` or ``identity``; the releases;
Ensembl's score; the splits and merges of a history event; where the later gene lies relative to the earlier one,
``places``; the databases and assembly of a cross reference; why it was taken, ``reason``). Each candidate lists the
indices of its steps (``path`` to the gene, or to the gene read where neither Ensembl's record nor a voting row
reaches it, ``final_path`` from the gene to the target). ``result.path.shared_identifiers``
lists every bridge considered, and ``result.path.refused`` the history steps refused.

.. literalinclude:: examples/concepts/07_explained.py
    :language: python

.. literalinclude:: examples/concepts/07_explained.out
    :language: text

Every result is a frozen dataclass with ``to_dict()``, strict JSON (``json.dumps(result.to_dict(),
allow_nan=False)`` works), and ``ConversionResult.from_dict`` reads it back.

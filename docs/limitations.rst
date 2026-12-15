.. _limitations:
.. _current-limitations:

=============================
Limitations and Known Costs
=============================

.. include:: performance/values.inc

What this version does not do yet, with how often it matters, and what it costs where that is not what a reader would
expect. Each limitation says how to see it in a result and what to do about it. The terms are those of
:doc:`concepts` and :doc:`reading`.

Each size is counted by the example beside it on the graphs of human, mouse, pig, rhesus and cynomolgus built with
Ensembl 116 (the five organisms the benchmarks judge), and the page shows what the example printed. A size that cites
**the benchmarks** is of this version's answers in the benchmark repository `idtrack-reproducibility
<https://github.com/theislab/idtrack-reproducibility>`_, which judges answers against Ensembl's files and the naming
authorities, family by family, and whose table of known limitations (``results/limitations/limitations.tsv``) counts
each limitation in the complete run of the families. The families' questions end at release 115, so they are asked of
graphs built to 115 by this version. Such a count is of the answers the benchmark judged wrong (each line answered under
the views ``best`` and ``all``, added together), or, for the comparison with other tools, of the lines of its read
sample on which IDTrack's answer (``result.targets()``) is not exactly the truth's genes (:doc:`comparison`). A size
that names one of the benchmark repository's **experiments** is of this version's answers on the graphs of 116, read
from that experiment's published tables; where an experiment divides its items into two halves, the size is of the half
held out until this version was frozen, unless the sentence says otherwise.

The examples open these five graphs and share four helpers:

.. literalinclude:: examples/limitations/01_open.py
    :language: python

.. literalinclude:: examples/limitations/01_open.out
    :language: text


Limitations
-----------

Without a release, a string is what it means today
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Without a release, a string is what it means today** (or at the target release; a string the graph does not hold
there is read at the latest release at which it holds), by design: what it meant at other releases is reported in
``result.other_readings`` (``reason="other_release"``, with its releases and the genes it gives), not answered.
``RNR1`` asked without a release is NR4A2's synonym, as Ensembl's records of release 116 have it; at release 90 it is
MT-RNR1, whose NCBI symbol it was at releases 86 to 93 and 95:

.. literalinclude:: examples/limitations/02_default_reading.py
    :language: python

.. literalinclude:: examples/limitations/02_default_reading.out
    :language: text

A name reused for another gene is so read by its present meaning in the default call. The symbols of the naming
committee at release 116 that have another meaning at other releases, which answers another gene:

.. literalinclude:: examples/limitations/03_other_meanings.py
    :language: python

.. literalinclude:: examples/limitations/03_other_meanings.out
    :language: text

To read a list's names as they were written, give the release the table was made with (``from_release``), or let the
list date itself (``from_release="infer"``, :doc:`dating`); the tools that take a dataset's features (the harmonizer,
the join, the vocabulary map) do the latter by default (:ref:`the two questions <reading-two-questions>`).

A string is read in every name database the graph holds, so without a release a symbol is read at the target release
wherever any of them gives it there, also where Ensembl's display name of the list's own release belonged to another
gene: in the benchmarks' marker lists asked without a release (CellMarker and PanglaoDB), mouse 44 and human 1,096
answers.

.. _limitation-dating:

What dating a list cannot tell
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**A human list made from a GRCh37 release after 75 is dated 74 or 75.** Ensembl froze GRCh37's gene set at release
75 and publishes it again with every later release (``homo_sapiens_core_87_37``), and the graph counts a release on the
assembly that serves it, so GRCh37 serves 75 and no later release: a list made from GRCh37's tables of release 87 is
dated 74 or 75, the gene set it holds, never 87. See it in ``ListDate.assembly`` (``GRCh37``).

**A list made of identifiers of several releases fits no single release.** Its range is the releases of its best
releases' band, and the identifiers of other releases are read where the graph holds them, at the range, or as without
a release (``read_at_fallback``). A model's vocabulary built from two references is such a list. See it in
``ListDate.found`` against ``ListDate.distinct``, and in the band of each kind (``ListDate.by_kind``).

**A short list cannot tell its release** (``ListDate.datable`` is false, and the sentence says so). Read at its range, a
name with one meaning there has one answer, and a name with several is a tie of them; give the year the list was written
(``written=``) to cut the range. The few names of one paper are such a list: in the benchmark repository's experiments
on names printed in papers, the names of one paper, dated together, fit a range a median of 43.5 releases wide (over all
2,652 papers that print primers, ``uc_lncrna``) and 69 releases wide (over all 4,247 association studies, ``uc_gwas``).
Of 76 names of the primers' papers that named more than one gene over the releases, read at the range their paper's
names date to, IDTrack answers 26 right, 41 with a tie that holds the primers' gene and 9 with another gene; read
without a release, 61 right and 15 with another gene. For the names of a paper, convert without a release, or with the
release you know.

**A list's range runs from the first to the last release it fits, also over releases it does not fit.** The band of a
kind of identifier (``ListDate.by_kind``) holds the releases its identifiers cannot tell apart from the best one, and
these need not follow one another; the range (``ListDate.range``) runs from the first of them to the last
(:ref:`dating-a-list`), so a list read at its range is read at the releases between the band's parts too. Of the
benchmark repository's 17,438 dated lists of its modest set (family D: lists of one release's identifiers, some with
a share of another release's), the range of 840 holds releases outside the band, which the benchmark judges wrong
(human 341 of 6,043, mouse 365 of 6,040, pig 134 of 5,355). A list whose band has a gap:

.. literalinclude:: examples/limitations/47_band_gap.py
    :language: python

.. literalinclude:: examples/limitations/47_band_gap.out
    :language: text

Read ``ListDate.by_kind[...].band`` beside the range; where it has gaps, give the release you know, or read the list
at the releases of the band one at a time.

**The two thresholds are stated defaults** (``DATABLE_YEARS``, ``RELEASE_LAG_YEARS``: :ref:`dating-constants`), not
yet measured on real lists.

.. _limitation-assembly-mapping:

Places across an assembly change
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Across an assembly change, places are compared through Ensembl's own mapping of the two assemblies, and only where
Ensembl publishes one.** Where it does (human NCBI36 to GRCh37 to GRCh38, mouse NCBIM37 to GRCm38 to GRCm39, pig
Sscrofa9 to Sscrofa10.2), a gene's place on the earlier assembly is carried onto the later one and a bridge needs the
two places to overlap, as on one assembly. Where Ensembl publishes no mapping (pig Sscrofa10.2 to Sscrofa11.1, pig
Sscrofa9 to Sscrofa11.1 across both changes, rhesus MMUL_1 to Mmul_8.0.1 and Mmul_8.0.1 to Mmul_10, cynomolgus
Macaca_fascicularis_5.0 to 6.0), two genes are told apart across the change only by the names of their chromosomes,
and a bridge can land on another gene of the same chromosome. Of the other organisms, Ensembl publishes mappings for
rat Rnor_5.0 to Rnor_6.0 and zebrafish Zv9 to GRCz10 to GRCz11 only; every other change of assembly of rat, zebrafish,
marmoset, chimpanzee, gorilla, rabbit and mouse lemur is told apart by the names of chromosomes alone, also rabbit's
move from Ensembl's scaffolds onto chromosomes at 59 to 60 (one genome in two systems of coordinates:
:doc:`organisms`).

How often it matters: every stable gene id whose history ends before release 116 is asked at its last release, and
those whose gene record names no gene at 116 are kept (the example also keeps every answer for the sections below).
By the assembly of the id's last release, how many of them only a bridge answers; and, of the pairs of genes that a
shared identifier links across two assemblies, each stable id on one chromosome and the two chromosomes of one name,
how many lie apart: where Ensembl publishes a mapping, those are the pairs the names of chromosomes alone would have
joined; where it publishes none, nothing holds them apart:

.. literalinclude:: examples/limitations/04_ended.py
    :language: python

.. literalinclude:: examples/limitations/04_ended.out
    :language: text

.. literalinclude:: examples/limitations/05_assembly_changes.py
    :language: python

.. literalinclude:: examples/limitations/05_assembly_changes.out
    :language: text

Such a bridge can follow any identifier the old gene carried, and every gene of the same chromosome that carries it
afterwards is a candidate. The first pig gene id of Sscrofa10.2 whose bridges reach two genes:

.. literalinclude:: examples/limitations/06_assembly_example.py
    :language: python

.. literalinclude:: examples/limitations/06_assembly_example.out
    :language: text

``inference=False`` turns bridges off; ``result.path.shared_identifiers`` lists each with its rule. In the benchmarks'
comparison with other tools, names read at an old release and carried so across an assembly change without a published
mapping are among the sampled wrong lines that :ref:`limitation-bridges` counts.

**Across a change of assembly, the gene that holds the old gene's transcripts is right less often where it only
overlaps the old place.** Where the record names no successor, the content's holder answers (:ref:`concept-ranking`);
the benchmark repository's experiment ``contests`` judges these answers by the nomenclature authorities' records, by the
class of the holder's place against the old gene's carried place. Through a change of assembly, on held-out human genes,
a holder at the identical place is right for 60 of 61, and one that only overlaps it for 28 of 35 (80 %, its 95 %
interval ending at 89.96 %, below the bar of 90 % that the benchmark sets for such a rule); within one assembly an
overlapping holder is right for 31 of 34. With ``explain=True`` the places of the answer's steps (``PathStep.places``)
say which case an answer is.

.. _limitation-copies:

Copies on patches and alternative loci
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Copies on patches and alternative loci are placed by Ensembl's assembly exceptions.** A copy's place is the region of
the reference sequence that its patch or haplotype replaces at that release (Ensembl's ``assembly_exception``), and a
gene outside that region lies apart from it (pig and the macaques have no assembly exceptions). Inside that region, and
for an LRG record (which has none), a copy bridges only through an id that it and the other gene carried at one release
and that names one gene at each such release (:ref:`concept-bridges`), which does not tell two genes of one region
apart. The rule also refuses a copy's link to its own gene where a family shares the id. The copies whose history ends
without a recorded gene, and the links through a shared identifier the search considered from them, by where the
other gene lies and whether the rules took the link:

.. literalinclude:: examples/limitations/07_copies.py
    :language: python

.. literalinclude:: examples/limitations/07_copies.out
    :language: text

**A name read as a gene whose own id lies outside the reference sequence at the target release answers another
gene.** The read gene's own id is never set apart for an Ensembl id asked directly (:ref:`concept-places`), but for a
name or another external identifier it is: where the record names that id, and the id lies on a patch or haplotype at
the target release, it is listed in ``alternative_locus_genes`` and the gene of the reference sequence at its place
answers. Human ``RNU6-318P`` read at 75 is ENSG00000207477, which the record carries to 116; the answer is
ENSG00000283256:

.. literalinclude:: examples/limitations/45_own_id_apart.py
    :language: python

.. literalinclude:: examples/limitations/45_own_id_apart.out
    :language: text

The modest set of the benchmark repository holds 2 such human lines (``RNU6-318P`` and ``RNU6-292P``, each read at
75); how many names of genes outside the reference sequence it concerns is not measured. Read ``result.record_answer``
beside the answer, or convert the read gene's id (``result.genes_read``).

.. _limitation-numbers:

Numbers that several numbering schemes share
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**A string of digits is read in every database whose ids are numbers.** These are NCBI's gene ids, and the numeric
Havana ids and RefSeq rows of early releases (:ref:`reading-rules`). A number that is no NCBI gene id of the organism can
therefore answer the gene whose Havana number it was: human ``1898``, an NCBI gene id that NCBI discontinued, answers
five genes of the MHC haplotypes through a Havana transcript number of release 52, and ``39152``, a spreadsheet's
serial number of a date that a symbol was turned into (MARCH11), answers ENSG00000099991 through a Havana translation
number of release 51. Named as an NCBI gene id, ``1898`` answers nothing. **A number written with a version that two
numbering schemes share is read where its version exists**: human numeric Havana translation ids of releases 50 and 51
carry a version, and ``2633.1`` without a release is read as the Havana id of release 51 (another gene than NCBI's
``2633``), with NCBI's reading reported beside it (``reason="unversioned_database"``):

.. literalinclude:: examples/limitations/08_numbers.py
    :language: python

.. literalinclude:: examples/limitations/08_numbers.out
    :language: text

The numbers with a version that are a Havana translation id and, without the version, an NCBI gene id:

.. literalinclude:: examples/limitations/09_numbers_size.py
    :language: python

.. literalinclude:: examples/limitations/09_numbers_size.out
    :language: text

The benchmarks count mouse 149 and human 123 such answers among NCBI gene ids of other organisms, and 6 human lines
(date serials and discontinued NCBI ids) in the comparison with other tools. Name the database of NCBI gene ids
(``from_database="NCBI gene (formerly Entrezgene)"``), give the release a table was made with, or write the NCBI id
without a suffix; keep symbols from being turned into dates before converting a table.

A version written with a leading zero
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**A version is read as it is written, so a version with a leading zero is a version the graph does not hold.**
``ENSG00000141510.020`` is ``unknown_version`` (never another gene), with the versions the graph holds listed in
``result.known_versions``, while ``.20`` is TP53's id. It concerns any versioned id written so, as a spreadsheet can
pad it. Write the version without the zero, or the id without its version:

.. literalinclude:: examples/limitations/10_leading_zero.py
    :language: python

.. literalinclude:: examples/limitations/10_leading_zero.out
    :language: text

.. _limitation-moves:

An id that Ensembl moves to another place
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**An id that Ensembl's history carries to another place answers that id.** Where Ensembl keeps a stable id across a
version event that puts the gene on another chromosome or strand, IDTrack follows the id as Ensembl does; the note
``places_apart`` (a warning) says that the history moved it, the explained path marks the step (``PathStep.places`` is
``"places_apart"``), and the record's row of evidence gives the event with Ensembl's score, which shows how weak it
is. Human ``ENSG00000115934`` read at 61 answers its own id at 116, a processed transcript on chromosome 12 from
release 62, although at 61 the id was a protein-coding gene on chromosome 19 (Ensembl's score of the event is low). Its
one transcript of release 61 is ATF7IP's at 116, a gene that lies apart from it: that transcript id was reused or
moved, and its row of evidence does not vote.

.. literalinclude:: examples/limitations/11_moves.py
    :language: python

.. literalinclude:: examples/limitations/11_moves.out
    :language: text

The stable gene ids whose versions lie, on one assembly, on chromosomes of two names or on both strands of one:

.. literalinclude:: examples/limitations/12_moves_size.py
    :language: python

.. literalinclude:: examples/limitations/12_moves_size.out
    :language: text

Where a move matters, convert with ``explain=True`` and read the ``places`` of the history steps.

An id kept while its transcripts moved to another gene
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Where Ensembl keeps an id listed while the transcripts it had move to another gene, the reads once counted under
the id belong to that other gene, and no answer by identifier places them.** With a release given and within one
assembly, IDTrack answers a tie of the id and the gene that holds more of its transcripts, with the note
``id_kept_content_moved`` (rule D of :ref:`concept-ranking`); otherwise the id. The benchmark repository's experiment
``recount`` counts a library's reads again at two releases and judges each gene by where its molecules lie: of the
pilot library's 14 detected genes that a join by gene id puts on another gene than their molecules, IDTrack answers 6
with a tie that holds the molecules' gene and 8 with another gene, and Ensembl's record, walked, all 14 with another
gene; over the recounted human libraries, of 50 detected genes whose id was kept while their molecules moved, IDTrack
answers 43 with such a tie and 7 with another gene. Only counting the reads again, or the overlap of the gene models,
places them. Keep such a tie as it is: the gene of the reads is among its genes.

An id whose transcripts another gene holds as much as the id itself
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**An id whose transcripts of the release read one other gene holds as much as the id itself gets no note.** The note
``id_kept_content_moved`` is given where one other gene holds strictly more of the id's transcripts of the release
read, counted by the transcripts that vote (rule D of :ref:`concept-ranking`); where one other gene holds exactly as
many, the answer is the id, from its record, with no note of it. Human ``ENSG00000276468`` read at 76 (it and
``ENSG00000283846`` each hold 1 of its 7 transcripts of release 76 at the snapshot release) answers itself with the notes
``outside_reference`` and ``lowest_score`` only. The pairs of a gene id listed at the snapshot release and the first
release of one of its versions where this happens:

.. literalinclude:: examples/limitations/38_equal_votes.py
    :language: python

.. literalinclude:: examples/limitations/38_equal_votes.out
    :language: text

Read the candidates' ``content`` in ``result.view("all")`` for such ids.

An id with two lives
~~~~~~~~~~~~~~~~~~~~

**An id that Ensembl retired and later brought back with an old version is one node with two lives.** Converted
into the gap between its lives, it answers by the life it starts from: human ENSG00000288686 (version 1 at 103,
version 2 at 104 to 107, absent at 108 and 109, version 1 again from 110), read at 107, answers at 108 the gene
ENSG00000290840 (XGY2), which holds most of its transcripts of release 107, and read at 110 nothing: the two lives are
two readings of one id, not one gene the record follows across the gap. The example counts the gene versions whose
releases have such a gap:

.. literalinclude:: examples/limitations/13_two_lives.py
    :language: python

.. literalinclude:: examples/limitations/13_two_lives.out
    :language: text

An id that is a transcript at some releases and a translation at others
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**An Ensembl id that names a transcript at some releases and a translation at others is one node.** The graph keeps
one node per identifier: Ensembl 107 gives a translation of IL2RB the id ENST00000515292, the id of a transcript of
LINC02497 (ENSG00000251182) at releases 58 to 96, so ``ENST00000515292`` read at 107 answers ENSG00000251182, not
IL2RB's ENSG00000100385. Ask by IL2RB's transcript, ``ENST00000703410``, or its gene:

.. literalinclude:: examples/limitations/14_one_node.py
    :language: python

.. literalinclude:: examples/limitations/14_one_node.out
    :language: text

A transcript id read at another release than the one asked
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**A transcript id that the graph holds at a release can still be read at another release when asked at it.** Human
``ENST00000329244`` asked at release 48 is read at 61 (``read_at_fallback``, the note ``read_at_another_release``), and
its answer is that of release 61. The result says so; why such an id is not read at the release asked is not
known. The transcript versions of the first release, each asked at that release, that are read at another:

.. literalinclude:: examples/limitations/15_transcript_elsewhere.py
    :language: python

.. literalinclude:: examples/limitations/15_transcript_elsewhere.out
    :language: text

Read ``result.read_at`` against the release asked; ask by the gene id where it matters.

A protein id that Ensembl replaced by another gene's protein
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**A protein id that Ensembl replaced by another gene's protein answers the gene that held it.** A translation id is
read as the gene that holds it at the release read, and that gene's record is followed; where Ensembl's history of
translations replaces the id by a translation of another gene, that replacement is not followed. Human
``ENSP00000520926``, replaced at 113 to 114 by ``ENSP00000521043`` of ENSG00000198964, answers ENSG00000243627. Of the
translation ids no longer listed at the snapshot release that Ensembl replaced by one other translation id listed
there in one gene, those that answer the replacing translation's gene, a tie holding it, another gene, or nothing:

.. literalinclude:: examples/limitations/37_replaced_protein.py
    :language: python

.. literalinclude:: examples/limitations/37_replaced_protein.out
    :language: text

Convert the replacing protein id, or its gene, where the protein's own history matters.

A symbol of the name authority can answer another gene
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**At its own release, a symbol of the organism's name authority can answer another gene** where Ensembl displays the
name for both genes, or for neither, and more databases give the other gene the name: Ensembl's display name ranks
first, then the support of the evidence (the authority's symbol wins against another gene's synonym only). Of up to
1,500 committee symbols per organism (a seeded sample), each asked at a release at which the committee names a gene with
it, the best answers that hold a gene the committee does not give the name there, and of them the ties:

.. literalinclude:: examples/limitations/16_authority.py
    :language: python

.. literalinclude:: examples/limitations/16_authority.out
    :language: text

Each candidate says whether an authority gave it the name (``Candidate.authority``) and whether it is the gene's display
name (``Candidate.display_name``); in rhesus the authority's names are themselves projected from human.

**Where Ensembl gives an approved symbol to two gene records, IDTrack answers one of them.** In the benchmark
repository's census of every approved human symbol (experiment ``knowledge``, both halves), IDTrack, given no release,
answers 206 of 42,228 with another gene id than the one in the committee's own column (a widely used updater: 126).
In 190 of the 206, release 116 itself carries two gene records under the symbol (the committee's identifier attached to
both in 188, the two overlapping on one region in 188); in 175 one is a transcribed pseudogene and the other a long
non-coding RNA gene of the same locus, the committee's column naming the pseudogene (174) and IDTrack the other, newer
record. Where recounted molecules can judge (49 of the 190), they lie on IDTrack's gene for 47. Of the other 16, in 7
the committee's column names a gene on a patch or alternate region and IDTrack one of the primary assembly, and in 3
IDTrack answers several genes. Such a symbol has two right answers in Ensembl, and IDTrack's names one of them.

**For symbols the committee knows, its own checker is ahead.** On the changed human symbols that the committee's
current file reads to a gene (experiment ``authority_record``, held-out half), the committee's table read in the order
approved, previous, alias is right for 98.9 % and IDTrack for 93.0 %, 6.0 points behind (5.2 to 6.9), of which 3.0
points are ties of IDTrack that hold the committee's gene. For a human symbol, read the committee's own table first,
and IDTrack where it gives no gene.

.. _limitation-other-sources:

A name that another source gives another gene
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**A string is read in every name source and database the graph holds at the release read, so the answer holds every
gene that any of them gives it.** Ensembl's display name ranks first, then the support (:ref:`concept-ranking`), and
the other genes are in ``view("all")``: human ``BBS1`` read at 69 answers BBS1, ENSG00000174483, and ``view("all")``
adds ENSG00000256349, a gene to which UniProt's gene name BBS1 is attached at 69. Where only copies on haplotypes or
patches display the name, a gene of the reference sequence that any source gives it is the answer and the copies are
listed apart (:ref:`reading-copies`), also when that gene is another gene: human ``HLA-DRB3`` at 70 answers a tie of
HLA-DQB1 and HLA-DRB1, which UniProt's gene names call HLA-DRB3 too, and lists the HLA-DRB3 genes of the MHC haplotypes
apart; named as an HGNC symbol it answers those genes:

.. literalinclude:: examples/limitations/17_other_sources.py
    :language: python

.. literalinclude:: examples/limitations/17_other_sources.out
    :language: text

A string that is also a value of another database (a symbol that is a clone name, a number that is an old Havana id)
names the genes of both. The benchmarks count these answers where the truth reads the display name or the authority's
file: a name of another name source, pig 2, mouse 854, human 3,237, rhesus 4 and cynomolgus 8 answers (in the
comparison with other tools 7 lines); a value of another database, pig 24,689, mouse 10,393, human 48,315, rhesus 5,194
and cynomolgus 1,697 answers (62 lines). Name the database (``from_database="HGNC Symbol"``) and read each candidate's
``entry_databases`` and ``display_name``.

.. _limitation-view-all:

The view ``all`` lists more genes than the answer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**The view of all genes lists, after the answer, every gene that a kind of statement below the deciding one names,
so taken as a set it is more often not the truth's set than the answer is** (``result.view("all")``). The answer
(``result.targets()``, the view ``best``) comes from the first kind of statement that names a gene
(:ref:`concept-ranking`); the view ``all`` adds the genes the other kinds name, with their rows of evidence, so that a
reader sees what else the evidence points to. On the benchmark repository's modest set, the view ``all`` that 0.1.3 had
exactly right is not exactly the truth's genes in this version on 21,663 lines: on 21,260 of them it holds every gene of
the truth and more, on 396 it lists genes where the truth expects none, and on 7 it lacks the truth's genes; on the same
lines the answer is right on 20,888. Of the gene ids whose history ends before release 116 without a recorded gene
(above), those whose view ``all`` holds more genes than the answer:

.. literalinclude:: examples/limitations/43_view_all.py
    :language: python

.. literalinclude:: examples/limitations/43_view_all.out
    :language: text

Take ``result.targets()`` as the answer, and read ``view("all")`` as what else the evidence names, never as the
answer.

.. _limitation-spellings:

A name in one letter case that another gene's link gives exactly so
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**A string in one letter case that a link gives one gene exactly so as its name is read as that gene's name, not as the
symbol that the name authority writes with the same letters in mixed case for another gene.** A string in one letter
case is read first as a mouse symbol without letter case only where it is not exactly a name of the release
(:ref:`reading-rules`). Where a link of another gene writes it exactly so as its name (some of UniProt's gene names and
Rfam's labels write mouse names in capitals: at 71 Rfam's label ``SNORD12`` names three snoRNA genes, and MGI's symbol
``Snord12`` a fourth), the string is an exact match of those links, and an exact match follows only them
(:ref:`reading-matching`): the answer is made from the genes those links reach, which hold MGI's gene for some such
strings and not for others. Reading such strings without letter case at the exact step would undo the exact match for
strings that do name a gene as typed, which is kept. The strings and releases of the mouse graph where this happens, and
how many of them answer MGI's gene:

.. literalinclude:: examples/limitations/39_one_case.py
    :language: python

.. literalinclude:: examples/limitations/39_one_case.out
    :language: text

Write the name as the authority writes it, or name the authority's database (``from_database="MGI Symbol"``): either is
read as MGI's symbol.

.. _limitation-case:

Symbols typed in small letters where symbols are written in capitals
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Where an organism's symbols are written in capitals, a symbol typed with small letters can answer another gene whose
synonym is spelt so.** The rule that reads a string against the organism's letter case first as a symbol without
letter case (:ref:`reading-rules`) holds where symbols are written in mixed case (mouse); in pig, the macaques and human
an exact synonym of another gene comes first: pig ``afp`` answers ENSSSCG00000001233, whose NCBI synonym is ``afp``,
not AFP, ENSSSCG00000008949, which ``afp`` named as a VGNC symbol answers. Of the committee's symbols of release 116
that name one gene, each typed in small letters and with a capital first, those that answer another gene:

.. literalinclude:: examples/limitations/18_case.py
    :language: python

.. literalinclude:: examples/limitations/18_case.out
    :language: text

Type the symbol as the authority writes it (``AFP``), or name its database. In the benchmarks' comparison with other
tools, 89 of the sampled wrong lines are strings matched only in another letter case (pig 41, rhesus 16, cynomolgus 15,
mouse 14, human 3), mostly aliases as NCBI's files type them: read as another gene's synonym, or as a synonym of the
gene the alias names where the truth, which reads no other case, expects none (pig ``NGN3`` answers NEUROG3,
ENSSSCG00000034488, through its synonym ``Ngn3`` of release 98).

A retired gene id whose gene record names no successor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Where Ensembl's gene history names no successor, IDTrack still answers from Ensembl's record of transcripts and
translations, also with inferred links off, where Ensembl's own service says that the gene has none.** The content
(:ref:`concept-content`) carries the old gene's transcripts to the gene that holds them, by Ensembl's own events of
transcripts and translations, from which Ensembl names no gene. In the benchmark repository's experiment ``tools``
(retired human gene ids, held-out half), of 3,508 ids whose gene record names no successor, Ensembl's service followed
to its end answers nothing for 3,468, and IDTrack with ``inference=False`` names a gene for 424, for 371 of them from
the record of transcripts and translations; a truth made of the gene history cannot credit these, and judges 417 of
the 424 undetermined and 7 wrong. With inferred links (the default), IDTrack answers a gene beyond the gene record on
1,034 of 9,659 retired ids, and another gene than the truth's on 74. Each such answer says what it rests on
(``result.decided_by``, the notes ``transcript_record``, ``same_coordinates``, ``shared_identifier``); where only
Ensembl's gene history may answer, read ``result.record_answer``.

.. _limitation-bridges:

Answers that only a bridge reaches
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Where Ensembl's history gives a gene no successor, an answer is the gene a bridge reaches, which no record of Ensembl
states.** A bridge needs an identifier that the two genes carried one after the other and places that overlap (or,
across an assembly change that Ensembl publishes no mapping for, chromosomes of one name:
:ref:`limitation-assembly-mapping`), so its gene is the plausible successor at that place, not one that Ensembl's
history or the place proves. Human ``ENSG00000198477`` (SUHW2 at 48, ZNF280B later, last at release 75), read at 48 and
converted to 76, answers ENSG00000275004, ZNF280B on GRCh38, through NCBI's id 140883, RefSeq's NM_080764 and the
symbol ZNF280B at the same place on chromosome 22. Of the gene ids whose history ends before release 116 and whose
record names no gene there, each asked at its last release (the answers kept above), by what decides the answer:
the transcripts (``content``), the gene at the identical place (``place``), a bridge (``shared_identifier``), a tie of
such genes (``tie``), or nothing (``None``):

.. literalinclude:: examples/limitations/19_bridges.py
    :language: python

.. literalinclude:: examples/limitations/19_bridges.out
    :language: text

The explained path shows the bridges of an answer (steps of the kind ``shared_identifier``) and
``result.path.shared_identifiers`` lists them; ``inference=False`` answers by Ensembl's history alone.

A name read at an old release whose genes' history ends is answered the same way. The names (a symbol, UniProt's gene
name, a clone-based name) that a database gives a human gene whose history ends without a recorded gene, each read at
the gene's last release, that only a bridge answers, with the first of them asked again without inference:

.. literalinclude:: examples/limitations/20_old_name_bridge.py
    :language: python

.. literalinclude:: examples/limitations/20_old_name_bridge.out
    :language: text

The benchmarks count the answers that only a bridge reaches and that do not lie at the old gene's place, where their
truth follows Ensembl's history alone: pig 41,718, mouse 323,105, human 1,049,214, rhesus 7 and cynomolgus 14 answers
over the families of Ensembl ids, names, external identifiers, lists and datasets, and in the comparison with other
tools 254 lines, with 47 more names read at an old release (pig 16, mouse 15, human 10, rhesus 6: at the old gene's
place, across an assembly change without a published mapping, or through a copy outside the reference sequence).

Judged by sequence instead, these answers are mostly right. The benchmark repository's experiment ``sequence`` aligns
a retired gene's transcripts to the genome of the target release; where the record ends and the sequence names one
gene there (held-out half), IDTrack's inferred answers (the gene at the identical place and links through a shared
identifier) are exactly that gene for 97.0 % in human, 96.8 % in mouse, 93.2 % in pig, 95.9 % in rhesus and 97.6 % in
cynomolgus; counted over every such id, IDTrack answers another gene for 0.4 %, 0.8 %, 1.4 %, 2.0 % and 0.3 %. Where
the old sequence lies in no gene of the target release, IDTrack leaves 99.2 %, 98.2 %, 99.4 %, 99.1 % and 99.9 % of the
ids unanswered. :doc:`organisms` gives the same measure on the other organisms.

Inferred answers on organisms on which nothing was developed
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**How often an inferred answer is right is established on human, mouse, pig and the two macaques, and not beyond
them.** The rules of inferred links were developed on these five organisms. On six that were never used to set a rule,
judged by sequence as above, the share of inferred answers that is exactly the sequence's gene is 92.8 % in chimpanzee
and 93.2 % in mouse lemur, but 79.0 % in gorilla, and 68.1 % in marmoset, where the benchmark could not judge it (its
instrument's controls fall short there, as in rat and rabbit); many of gorilla's and marmoset's inferred answers are
ties that hold the right gene (:ref:`where inferred answers were judged <organisms-inferred>`). On these organisms, read
an inferred answer with its notes, or ask with ``inference=False``, which answers from rows of Ensembl's tables alone
(the record and the content).

A symbol of an old release answered with an LRG record
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**A human symbol read at an old release can be answered with an LRG record as its gene.** LRG records are listed
apart from the genes of an answer (:ref:`reading-copies`), but where a symbol's genes' history ends and the record is
the gene the search reaches, the record is the answer: ``ORAI1`` read at 65 and converted to 116 answers ``LRG_93.1``
(the note ``outside_reference``), while ORAI1 at 116 is ENSG00000276045. The harmonizer names such a feature after the
record. The committee's symbols of release 65, each read there and converted to 116, that are answered with an LRG
record:

.. literalinclude:: examples/limitations/21_lrg_names.py
    :language: python

.. literalinclude:: examples/limitations/21_lrg_names.out
    :language: text

The benchmarks count 1 human feature of their datasets so answered. Convert the gene of the record (``LRG_93``
answers it), or ask the symbol at the target release.

.. _limitation-records:

Cross references of other databases travel with an answer and decide nothing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**The cross references that Ensembl attaches to a gene (a naming committee's id, the NCBI gene, a protein or
transcript entry, a family's accession) are shown with an answer as rows of evidence (``record_key``) and never decide
it.** Where Ensembl's record, the content and the place are silent, the answer is the one a shared identifier
reaches, not the gene that holds the gene read's cross references today, even where those cross references name one
gene. What a cross reference says depends on its database: where such cross references alone name a gene, judged by
sequence, those of every database but Ensembl's clone-based names are right for 90 to 100 % of the judged ids and the
clone-based names (``Clone_based_ensembl_gene``) for 7 to 29 %, and a family's accession (Rfam) is held by many genes
at once (the benchmark repository's experiment ``contests``, ``tables/keys_by_database.tsv``). No rule of which cross
references may decide is built.

A retired gene whose accession another gene holds today
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**A gene that Ensembl retired without a successor can answer another gene than the one that holds its accessions
today.** Where Ensembl retired a gene and filed its accession (an NCBI gene id, a UniProt or miRBase accession) on
another gene before, or without, giving the accession to the gene that holds it at the last release, the retired id,
asked at its last release, can travel by its transcripts or a bridge to another gene than the one the accession names
now. Of the gene ids whose history ends without a recorded gene and that carried at their last release an accession
that another gene carries at release 116 (accessions of families such as Rfam not counted), how many answer that gene,
another gene, or nothing, with the first that answers another gene:

.. literalinclude:: examples/limitations/22_retired_accession.py
    :language: python

.. literalinclude:: examples/limitations/22_retired_accession.out
    :language: text

Ask by the accession or the name at the target release (``convert("MI0000077")``), which answers the gene that holds it
then; ``result.path.shared_identifiers`` shows a bridge taken.

A split gene converted to an external database
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**A gene whose history splits, converted to an external database, answers no identifier where the genes of its answer
have none, although another gene that ``view("all")`` lists has one.** The answer is first a gene, decided as Ensembl
genes (:ref:`concept-ranking`), and the identifiers are those of the genes of that answer; where none of them has one,
the result is those genes (``no_target``), in ``view("all")`` too, and the other genes a statement names are listed as
genes only. Of the Ensembl gene ids
whose history ends and splits (several genes in ``view("all")``), each converted at its last release to every external
database of release 116, those with at least one database where this happens, and the pairs of id and database:

.. literalinclude:: examples/limitations/23_split_external.py
    :language: python

.. literalinclude:: examples/limitations/23_split_external.out
    :language: text

Convert to Ensembl genes first, then each gene of ``view("all")`` to the database (``convert(gene, to_database=...)``),
which gives each descendant's identifiers.

.. _limitation-split-place:

A split answers every recorded successor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Where Ensembl's history splits a gene, the answer is a tie of the successors the record names** (:ref:`concept-ranking`,
rule B): no statement chooses among them. Each successor carries, as rows of ``result.evidence`` that decide nothing,
whether it lies at the old gene's place (``nearest_place``, with its class) and how many of the old gene's transcripts
it holds (``Candidate.content``), and the tie's notes say so; Ensembl's score orders the listing. Which successor is
"the" gene depends on the notion a judge holds: the copy at the old place, the copy a nomenclature committee pairs with
the old record, or the gene that holds the transcripts, and among tandem copies these differ. Pig
``ENSSSCG00000010099`` read at 106 is a tie of ENSSSCG00000052017 and ENSSSCG00000052117, of which the second covers
half of the old gene's place and holds its transcripts. The gene versions that, read at their first release, the record
leads to several genes at the snapshot release, by the status of their answer:

.. literalinclude:: examples/limitations/24_split_tie.py
    :language: python

.. literalinclude:: examples/limitations/24_split_tie.out
    :language: text

To keep one gene per feature of a count matrix, choose among the tie by the rows the result gives.

RefSeq_mRNA in mouse releases 80 and 81
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**In mouse releases 80 and 81, RefSeq_mRNA also holds predicted and RefSeqGene accessions.** Ensembl attaches
gene-level RefSeq accessions of every kind to mouse genes at these releases under ``RefSeq_dna``, which continues
RefSeq_mRNA; the forms that never moved to another RefSeq database are filed under that main continuation, since
RefSeq_mRNA has no identifier scheme of its own. Converted to ``RefSeq_mRNA`` at 80 or 81, a gene can answer ``XM_``,
``XR_`` and ``NG_`` accessions beside its ``NM_`` ones, and a few genes answer a value that is no accession at all but
a name (``Gm5229`` of ENSMUSG00000037064 at 80, one of the gene's MGI symbols); pig has ``XR_`` accessions under
RefSeq_mRNA at early releases. The values of RefSeq_mRNA that genes carry at a few releases, by their prefix:

.. literalinclude:: examples/limitations/25_refseq.py
    :language: python

.. literalinclude:: examples/limitations/25_refseq.out
    :language: text

The prefix says what an accession is (``NM_`` an mRNA, ``XM_`` and ``XR_`` predicted, ``NG_`` a RefSeqGene record); ask
``RefSeq_mRNA_predicted`` or ``RefSeq_ncRNA_predicted`` for the predicted ones, and drop the values that are no
accession.

The support of a name counts other letter cases
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**The support of a name counts a database that writes it in another letter case.** Typed in mixed case, a mouse
symbol is the display name only as its database spelt it, but the number of databases that attach it to a gene
counts UniProt's gene name in capitals too. At release 62, where UniProt's names are read on translations, some MGI
symbols name two genes or more and UniProt names some of them in capitals, so that support alone makes one gene the
answer: ``Adora3`` at 62 answers ENSMUSG00000000562, which MGI, NCBI and UniProt name, not the tie with
ENSMUSG00000074344, which MGI and NCBI name:

.. literalinclude:: examples/limitations/26_support_case.py
    :language: python

.. literalinclude:: examples/limitations/26_support_case.out
    :language: text

``view("all")`` lists the other gene, and each candidate's ``entry_databases`` names the databases counted.

.. _limitation-suffix:

Single-cell suffixes after a name that is no authority's symbol
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**A suffix of single-cell tools after a name that is no symbol of the name authority at the release asked about can be
read into another gene's synonym.** The rule that keeps ``SRF.1`` from SPATA6's synonym ``SRF-1`` (:ref:`reading-rules`)
needs the string before the suffix to be a symbol that a name authority gives at the release asked about (without a
release, the target release), also where the synonym is read at another release. Cynomolgus ``CAV1`` is NCBI's symbol
at releases 91 to 102 and HGNC's at 103 to 114, but only UniProt's name at 115, so ``CAV1-1`` is read at 98 as
``Cav1.1``, a synonym of CACNA1S, and answers ENSMFAG00000037274, while ``CAV1-1`` asked at 98 is not found; human
``FY.1`` is TBCK's synonym ``FY-1``. A string that is exactly a synonym or a name of another gene is that gene's, as
everywhere; in a batch with the name it repeats, as a single-cell matrix holds it, such a string is that name's copy:

.. literalinclude:: examples/limitations/27_suffix.py
    :language: python

.. literalinclude:: examples/limitations/27_suffix.out
    :language: text

**In a batch, a name that the graph spells in another letter case can be taken for a copy of another item.** The rule
of copies (:ref:`reading-rules`) keeps an item that is a name at any release from being a copy; it looks the name up
as the graph spells its node, in one letter case. Pig ``BHMT-2`` is a name of releases 67 to 82, and the graph's node
of it is spelt ``bhmt-2``: alone, ``BHMT-2`` is read without letter case and answers ENSSSCG00000054426; in a batch
beside ``BHMT`` it is taken for that item's copy and answers BHMT's gene, unlike the same string alone:

.. literalinclude:: examples/limitations/44_batch_copy.py
    :language: python

.. literalinclude:: examples/limitations/44_batch_copy.out
    :language: text

The benchmark repository's modest set holds 16 lines of this one pig name; how many names of a graph are spelt in
another letter case than at some release that writes them is not measured. Give the release (``from_release=67``),
at which the batch and a single call agree, or convert such names alone.

.. _limitation-lrg-gene-ids:

The GRCh37 gene ids of LRG records list their answer among the copies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**An LRG record's gene id of the GRCh37 releases answers the gene the record describes, but its result lists that
gene among the copies set apart, and not the record.** ``LRG_7_g1`` answers ENSG00000141837 (CACNA1A) with that gene in
``alternative_locus_genes``, while ``LRG_7`` and ``LRG_7t1`` answer the same gene with the record ``LRG_7.1`` listed
apart (:ref:`reading-copies`). It concerns the ids of the form ``LRG_<n>_g<k>`` in the human graph; the transcript and
translation ids of those releases (``LRG_<n>_t<k>``, ``LRG_<n>_p<k>``) list the record as the record's own ids do. The
example counts the three forms:

.. literalinclude:: examples/limitations/28_lrg_ids.py
    :language: python

.. literalinclude:: examples/limitations/28_lrg_ids.out
    :language: text

The answer is right; code that drops the genes of ``alternative_locus_genes`` from a result would drop it. Convert by the
record's id (``LRG_7``) or by the gene, or keep ``result.targets()`` whatever ``alternative_locus_genes`` holds.

A string that only looks like a versioned Ensembl id, in a batch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**In a batch, a string that looks like an Ensembl id with its version but is none can be read as the copy of the same
string without the version.** An Ensembl id with a suffix is never a copy (:ref:`reading-rules`), but a string with a
letter of another script or an emoji in it is not read as an Ensembl id, so beside the same string without ``.2`` it is
taken for that item's copy, its version for a single-cell tool's suffix. The answer is the same (``not_found``), but
the result is the other item's: its note names the string without the version, and a reading offered beside the
string alone (:ref:`reading-offered`) is not offered:

.. literalinclude:: examples/limitations/46_batch_lookalike.py
    :language: python

.. literalinclude:: examples/limitations/46_batch_lookalike.out
    :language: text

The benchmark repository's tests of determinism meet it in 6 cynomolgus strings of look-alike letters and emoji. Clean
such strings before converting, or convert them alone.

Low-9 quotation marks
~~~~~~~~~~~~~~~~~~~~~

**Low-9 quotation marks are not read as quotes.** The quotation marks removed around an identifier are Unicode's
initial and final quotes and the ASCII ones (:ref:`reading-cleaning`); the low-9 marks that open a quotation in German
and other languages (``„`` and ``‚``) belong to Unicode's category of opening punctuation together with the brackets,
and no property of Unicode tells the two apart, so ``„TP53“`` and ``‚TP53‘`` are not found (never another gene).
Remove them before converting:

.. literalinclude:: examples/limitations/29_low9.py
    :language: python

.. literalinclude:: examples/limitations/29_low9.out
    :language: text

.. _limitation-databases:

Databases the graph does not hold
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Identifiers of databases that the graph does not hold answer nothing.** A graph holds the databases that its
externals configuration selects (``idtrack/default_config/<organism>_externals_modified.yml``;
:py:meth:`idtrack.API.external_databases` lists them), and the shipped configurations do not select RNAcentral,
the International Protein Index (IPI, whose accessions Ensembl attached to human proteins up to release 70 and to mouse
proteins up to 73), UniProt's secondary accessions and entry names (but the entry names that early releases display as
genes' names); the name authorities' own ids (HGNC, MGI, VGNC, RGD and ZFIN ids) are held as cross references of the genes
(:ref:`selected-databases`), which no conversion reads (UniProt's isoforms, held so too, are read by the rules of their
form: :ref:`reading-forms`). Such an identifier is not found, never another gene, unless the same string is an
identifier of a database the graph holds: human ``Q15086`` (a secondary accession of TP53's P04637),
``URS0000761A87`` (RNAcentral's id of a MALAT1 transcript), ``P53_HUMAN`` and ``IPI00025087``, mouse ``MGI:98834``
(Trp53) and pig
``VGNC:100174`` are not found. At mouse release 49 Ensembl's GTF names many genes by their MGI accession, so these
names are not found at 49 either (``MGI:2687328``):

.. literalinclude:: examples/limitations/30_not_held.py
    :language: python

.. literalinclude:: examples/limitations/30_not_held.out
    :language: text

In the benchmarks, 79,786 mouse answers to names of release 49 are such accessions (and 16 cynomolgus answers to names
that are accessions of another database), and 6 mouse lines of the comparison with other tools. The probe set ids of
expression arrays are no identifiers of a graph either: Ensembl's tables attach them to transcripts at releases 48 to 55
only (``AFFY_HG_U133_Plus_2`` and other array databases), and the shipped configurations do not select them. Read an
array's table by the platform's column of gene ids or symbols (its annotation), not by the probe's own id. Ask by the
primary accession, the symbol or the Ensembl id; to read another database of Ensembl, build a graph whose configuration
selects it (:doc:`databases`).

.. _limitation-no-cross-references:

A release without cross references
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**At a release at which Ensembl publishes no cross references, a graph holds no external identifier.** Ensembl's tables
of marmoset release 105, the first release of mCalJac1.pat.X, hold no cross reference of any database (their dumps of
``xref`` and ``object_xref`` are empty); the build says so, and no externals configuration can add any. Ensembl ids of
105 convert as at any release. A symbol or another external identifier asked at 105 is read at another release (the
note ``read_at_another_release``), and a conversion to 105 into an external database finds no identifier there
(``no_target``, the note ``no_id_in_final_database``), where releases 104 and 106 answer. Convert to 104 or 106 for
external identifiers of that time.

.. _limitation-mgi-havana:

MGI's symbols of mouse releases 48 to 54 that are Havana ids
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**At mouse releases 48 to 54, a gene whose MGI symbol was its Havana id has no MGI symbol in a conversion.** MGI gave
genes without a symbol of their own their Havana gene id as their symbol, and Ensembl's records of those releases
file it as the gene's ``MGI Symbol`` label (``OTTMUSG00000000990`` of ENSMUSG00000018925 at release 52; MGI keeps it
as a withdrawn symbol of the gene, now Heatr9). The graph files every string of Havana's identifier scheme under
``Havana gene`` (:ref:`database-filing`), so ENSMUSG00000018925 converted at 52 to ``MGI Symbol`` answers the gene
itself with ``status="no_target"``, while ``Havana gene`` answers ``OTTMUSG00000000990`` and, at release 116,
``MGI Symbol`` answers ``Heatr9``:

.. literalinclude:: examples/limitations/31_mgi_havana.py
    :language: python

.. literalinclude:: examples/limitations/31_mgi_havana.out
    :language: text

The benchmarks ask 1,534 such conversions (374 genes, releases 48 to 54) and count 2,365 of their 3,068 answers wrong.
Convert to ``Havana gene`` at these releases, or to ``MGI Symbol`` at a later release.

.. _limitation-mirbase:

miRBase's names on miRNA genes only
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**The graph holds miRBase's names and accessions on genes of a miRNA biotype only, and leaves out an entry that Ensembl
gives to genes at two loci.** Such a name therefore answers the miRNA gene, or nothing, where Ensembl's records give it
to other genes too. At release 76 Ensembl displays the names of rhesus and pig miRNAs also for their host genes: rhesus
``mml-mir-126`` at 76 answers the miRNA gene ENSMMUG00000032649, not its host EGFL7 (ENSMMUG00000026981), whose
display name it is there too:

.. literalinclude:: examples/limitations/32_mirbase.py
    :language: python

.. literalinclude:: examples/limitations/32_mirbase.out
    :language: text

The benchmarks count 42 answers to a miRBase name that is not found (human 4, pig 14, rhesus 24) and, among the
display names of miRBase and of names of several genes at early releases, answers read at another release (pig 15,
mouse 4, human 71, rhesus 40). Ask by the gene's Ensembl id or its symbol (``MIR126``).

**A miRNA's name can be attached to another locus's gene in Ensembl's tables than in its gene annotation file.** At
mouse release 73, Ensembl's cross references give ``mmu-let-7d`` and ``mmu-mir-29b-2`` (as MGI symbols and miRBase
labels) to ENSMUSG00000065453 and ENSMUSG00000065412, and IDTrack answers those genes, while the gene annotation file
of that release names other genes with them (for mmu-let-7d, ENSMUSG00000097375):

.. literalinclude:: examples/limitations/33_mirna_locus.py
    :language: python

.. literalinclude:: examples/limitations/33_mirna_locus.out
    :language: text

Where the locus matters, check a miRNA's answer against the annotation file the data was made with.

Synonyms that are fragments of UniProt's evidence text
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**A few synonyms are fragments of UniProt's evidence text.** The graph drops a synonym that carries the evidence
UniProt writes in a gene name (``{ECO:...}``), but where Ensembl's rows split such a text, the piece without its
opening brace stays a synonym of the gene (``GNECO:0000312|HGNC:HGNC:11125}`` is UniProt's synonym of SUMO2 at release
79). They name the gene they came with and are reached only by typing such a string;
:py:meth:`idtrack.API.names_of` lists them among a gene's synonyms. The example counts them:

.. literalinclude:: examples/limitations/34_evidence_text.py
    :language: python

.. literalinclude:: examples/limitations/34_evidence_text.out
    :language: text

.. _limitation-cross-references:
.. _limitation-databases-records:

What IDTrack reads of an identifier, and what its own database states
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**IDTrack reads an identifier as Ensembl attached it at the releases of the graph, and never as the database that
issued it describes it today.** Ensembl's tables are the record IDTrack reads; where NCBI, RefSeq, UniProt or a naming
committee give an identifier another gene, or none, in their own files, the answer is still the gene of Ensembl's cross
references. So:

* a symbol is read as Ensembl attached it at the releases of the graph, not by its naming committee's current record:
  a renaming by the committee that Ensembl has not taken up is not followed, and a symbol the committee gave to a gene
  only after the graph's last release is not read as that gene's;
* an NCBI gene id or a UniProt accession that Ensembl never attached is not found, whatever its database states about
  it;
* a secondary UniProt accession is not read through its primary accession: it is found only where Ensembl attached the
  secondary accession itself;
* what a database withdrew, discontinued or deleted is not marked as such: the answer is the gene Ensembl last attached
  the identifier to, read at that release (``result.read_at``), and nothing in the result says that its database no
  longer keeps it.

Rhesus ``100425060`` answers ENSMMUG00000002917, the gene Ensembl gives NCBI's id 100425060, while NCBI's
``gene2ensembl`` gives it ENSMMUG00000049684; mouse ``668009``, an NCBI gene id that NCBI discontinued and that
Ensembl's records keep as a synonym of a gene's NCBI or UniProt link, answers ENSMUSG00000078896
(``match="synonym:exact"``, read at release 87), while NCBI's gene history gives the id's successor to
ENSMUSG00000078879:

.. literalinclude:: examples/limitations/35_cross_references.py
    :language: python

.. literalinclude:: examples/limitations/35_cross_references.out
    :language: text

How often the two differ: the benchmark repository compares, at release 115, the databases' own files (NCBI's
``gene2ensembl`` and ``gene2refseq`` and UniProt's ``idmapping_selected``, as fetched in November 2026) with the
identifiers Ensembl gives a gene, and finds another gene or none for these shares of them: NCBI gene ids cynomolgus
52.8 % (7,158 of 13,563; no gene 6,554), rhesus 12.6 % (2,695 of 21,446); RefSeq accessions cynomolgus 44.8 %, rhesus
39.9 %; UniProt accessions cynomolgus 5.4 %, rhesus 14.4 %, pig 38.6 %. NCBI's files give pig's ids to the genes of
another Ensembl annotation of pig (``ENSSSCG00220...``), so none of them names a gene of the reference assembly; human
and mouse were not compared. In the benchmarks' comparison with other tools, 3 mouse lines are NCBI gene ids that NCBI
retired and Ensembl keeps as synonyms. Where it matters which gene a database gives its own identifier today, check
the answer against that database's own file or service.

**What a database withdrew is answered with the gene Ensembl last attached it to.** In the benchmark repository's
experiment ``connected`` (human, held-out half), IDTrack answers a gene for 1,244 of the 1,522 NCBI gene ids that
NCBI's own record marks discontinued (81.7 %), and for 20,392 of the 21,150 unreviewed UniProt accessions that UniProt
deleted (96.4 %); by each database's own record, none of them has a gene. ``result.read_at`` shows the release of the
last attachment.

**An NCBI gene id is read through the genes Ensembl attached it to, and NCBI's own history read first is ahead.** On
the human NCBI gene ids of the same experiment that NCBI's record leads to a gene, NCBI's history file read to the id
that survives, then Ensembl's table of the target release, is right for 67.2 %, 4.4 points ahead of IDTrack (1.1 to
8.0), and that file first with IDTrack where it gives no gene for 69.0 %. Of the living NCBI gene ids that Ensembl's
table of today no longer attaches and that NCBI pairs with an Ensembl gene, IDTrack answers another gene than NCBI's
pairing for 27.5 % in human and 29.8 % in mouse. On tables keyed by NCBI gene ids (experiment ``crossmodal``),
IDTrack is behind the sources tried in turn by 2.0 points on the mouse array GPL1261 and by 0.8 points on a mouse
chromatin annotation (geneAnnoMm10).

Keep what a database has withdrawn as withdrawn: read the database's own history file first, and ask IDTrack where it
is silent.

Names that only NCBI used
~~~~~~~~~~~~~~~~~~~~~~~~~

**Names that only one database used, most of them NCBI's placeholder names (LOC and a number), are read right about
half the time.** A ``LOC`` name is read as the NCBI gene id inside it (:ref:`reading-forms`), so it answers the genes
Ensembl attached that id to. In the benchmark repository's experiment ``authority_record`` (held-out half), of the
changed symbols of NCBI's era that the committee's current file does not read, IDTrack reads 49.5 % right (48.0 to
51.1); of those of the form ``LOC`` and a number (88 % of them), IDTrack reads 48.7 % right, and NCBI's own files read
directly (the number as an NCBI gene id, its history to the id listed today, its pairing with Ensembl's genes) 56.5 %.
For such names, read NCBI's own files first.

.. _limitation-pairs:

Two datasets that share gene ids join best by gene id
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**The harmonizer is for pooling datasets written at many releases, not for one pair of datasets of one reference.**
It reads each dataset at its own date and converts every feature to the target release (:doc:`harmonization`), so a
feature whose gene the target release no longer lists, or whose answer is a tie, leaves the shared space; a plain join
by gene id keeps every id the two datasets share. In the benchmark repository's experiment ``integration`` (twelve
public datasets of one tissue, every pair of them; the experiment's open half, which development could see), a join by
gene id loses 16.0 genes a pair and joins two genes in one row in none, the harmonizer loses 46.4 and joins 0.99 a pair;
pooled, all twelve together, the harmonizer loses the fewest genes of the truth's shared space (22 of 31,476, the join
by gene id 44). A classifier of cell types trained on the harmonizer's feature space labels a held-out dataset 0.27
points worse than on the join by name's (-0.82 to 0.38): no result downstream moved. For two datasets that carry gene
ids of one assembly, join them by gene id; pool many datasets with the harmonizer.

Reading a model's padded targets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Reading the targets of a model's vocabulary with IDTrack did not improve the model's output.** A model fine-tuned
on a vocabulary that exact matching pads (genes it cannot find are filled in) has adapted to the padding. In the
benchmark repository's experiment ``uc_models`` (its open half), on the 10 test conditions of a tutorial whose target
exact matching pads, the model's output (the correlation of the change of the most changed genes) is 0.866 where IDTrack
read the targets and 0.922 where exact matching padded them (-0.056 on the mean of three seeds; lower in 9 of the 10
conditions and in each seed). What IDTrack gives here is the reading of the targets, not a better model.


.. _known-costs:

Known costs
-----------

:doc:`performance` gives the build, load, memory and conversion times of each organism, measured with this version.

A name that is the display name of very many genes takes seconds on every call
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Ensembl displays the names of some RNA families for hundreds or thousands of genes, and ranking them by their
display names takes time that grows with the number of genes, each time such a name is asked: nothing is kept between
calls. These names make the slowest calls of pig and the macaques (:doc:`performance`, the slowest conversion). The
genes such names reach, and how long one call takes (the largest families, thousands of genes, take more than ten
seconds):

.. literalinclude:: examples/limitations/36_costs.py
    :language: python

.. literalinclude:: examples/limitations/36_costs.out
    :language: text

The slowest such call measured with this version is of zebrafish, a label asked without a release: 47 to 59 seconds a
call in the sweep of the twelve graphs (``tools/sweep_conversions.py``), although its search counts under 6,000 states
(:ref:`limitation-budget`); the time goes into the paths and notes of the candidates of a tie of very many genes.
Convert such a name once and reuse its result; in one :py:meth:`idtrack.API.convert_many` each distinct string is
converted once.

A copy of a name that many genes share costs time in proportion to its tie's size
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In a batch, an item that is another item with a suffix (a name a single-cell tool made unique, :ref:`reading-rules`)
is answered as that item, and its notes are written for it again. The notes of a tie take time that grows with the
number of its genes: per copy, about |perf_ties_per_gene| for each gene of the tie, for |perf_ties_per_gene_of| names
that name the most human genes at release |perf_ties_release| (:ref:`measured <time-and-memory-ties>`). A matrix whose
annotation gives one name to many genes holds such copies: |perf_ties_name|, the name of the most genes
(|perf_ties_genes|), takes |perf_ties_alone_s| alone, |perf_ties_copies_s| with |perf_ties_copies| copies
(|perf_ties_per_copy| a copy) and |perf_ties_every_s| with a copy for each of its other genes (|perf_ties_every|
copies). The cost changes no answer and no note. The name is the one that names the most genes at the release, found
from the graph:

.. literalinclude:: examples/limitations/41_tie_copies.py
    :language: python

.. literalinclude:: examples/limitations/41_tie_copies.out
    :language: text

A list read at a range of releases is converted once at every release of the range
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Read at a range (:ref:`dating-at-a-range`), each identifier is converted at every release of the range that the graph
covers, also where its readings at those releases are the same: two releases at which a string reaches the same gene
can still differ in what the search finds from there, so no release is left out. The time follows the width of the
range times the list: on human, |perf_range_items| identifiers take |perf_range_widest_s| at |perf_range_widest|
releases, |perf_range_growth| times as long as at one (:ref:`measured <time-and-memory-range>`, each call in a process
of its own). The same list of 200 gene ids at one release and at ranges of 5, 20 and 50, in the process that runs this
page's examples:

.. literalinclude:: examples/limitations/40_range.py
    :language: python

.. literalinclude:: examples/limitations/40_range.out
    :language: text

Give the release where it is known (``from_release=<release>``); where it is not, date the list first
(:py:meth:`idtrack.API.date_list`) and read it at the range its identifiers fit, rather than at a wide range chosen by
hand.

.. _limitation-budget:

A name that once named hundreds of genes takes a minute or two; a budget of states bounds every search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every search has a budget, counted in the steps of its own work and never in time
(:py:class:`idtrack.settings.SearchSettings`, ``budget_states``: 10,000,000 search states by default; a state is a
gene at a release that the walk of Ensembl's record reaches, a node that the walk through shared identifiers expands,
a transcript or translation whose own record is read, and each lineage of one carried an event on or looked up at
the target release). A search therefore stops at the same state on every machine, and no conversion reads the clock:
a limit of time exists only where a caller gives one (``budget_seconds``), and under it the same asking can raise on a
slow machine and answer on a fast one.

The default is the round number above the largest search measured, since a whole result comes before a fast one, and
a search that would never end still stops after an amount of work that no machine changes. Measured on the twelve
graphs of Ensembl 116 (``tools/sweep_conversions.py``, its measure ``states``: 300,000 strings of human and of mouse
and 60,000 of each other organism, of every kind, each asked alone without a release, with one and with a wrong one,
with and without inferred links, to release 116 and to an earlier one: 13.8 million askings), the largest search of
each organism counts:

.. list-table::
    :header-rows: 1
    :widths: 22 18 22 38

    * - Organism
      - Askings
      - States of the largest search
      - What it is
    * - Human
      - 3,437,232
      - 6,371
      - a name of many genes (a tie)
    * - Mouse
      - 3,418,980
      - 4,153,903
      - a family's name read at release 52 (a tie, about 70 to 90 s)
    * - Pig
      - 698,400
      - 230,348
      - a family's accession read at release 60 (a tie)
    * - Rhesus
      - 694,828
      - 187,239
      - a family's name read at release 53 (a tie)
    * - Cynomolgus
      - 682,600
      - 9,822
      - a name of many genes (a tie)
    * - Rat
      - 690,488
      - 3,422,014
      - a family's accession read at release 57 (a tie, about 50 to 65 s)
    * - Zebrafish
      - 697,380
      - 6,293,041
      - a family's accession read at release 59 (a tie, about two minutes)
    * - Marmoset
      - 709,868
      - 12,612
      - a name of many genes (a tie)
    * - Chimpanzee
      - 687,160
      - 13,989
      - a name on a chromosome's many genes
    * - Gorilla
      - 693,420
      - 10,297
      - a family's accession read at release 61 (a tie)
    * - Rabbit
      - 693,776
      - 42,209
      - a name of many genes (a tie)
    * - Mouse lemur
      - 694,020
      - 11,809
      - an identifier that reaches no gene at the target


Every search measured ends under the default, which leaves a margin of 1.6 over the largest; 14 askings count more
than a million states, all of mouse, rat and zebrafish, and no human search counts 10,000. The searches of millions
of states are of names that once named many genes with a long history, and they are the cost: a mouse clone name that
names one gene today was given, at releases 52 and 53, to several genes of a cluster of small nucleolar RNA genes
whose records lead to more than a hundred genes at release 116. Asked without a release it answers the gene of today
at once, and following its earlier meaning for the listing beside the answer (:ref:`reading-two-questions`) takes
the seconds below (1.7 million states); the family's name read at release 52 answers a tie of more than a hundred
genes after about a minute.

A smaller ``budget_states`` bounds a call more tightly (for one call, or ``API.load(path,
search=SearchSettings(...))`` for every call of an API), and a result says what was not done. A search of the answer
itself past its budget raises :py:class:`idtrack.errors.SearchBudgetExceededError` (in a batch, the item's status
``error`` with that type in ``result.error``). A reading that is only listed beside the answer never costs the
answer: a meaning whose search needs more than the budget is listed with its releases and without genes
(``reason="not_followed"``), with the note ``other_reading_not_followed``, and the answer, its status and what decided
it are those of the whole call:

.. literalinclude:: examples/limitations/42_other_meaning.py
    :language: python

.. literalinclude:: examples/limitations/42_other_meaning.out
    :language: text

The harmonizer reads its own result cache slowly
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Constructed again over a valid result cache, :py:class:`idtrack.harmonize.HarmonizeFeatures` takes about as long as
converting every feature again: the time goes into reading each stored result back into its typed form. Keep the
harmonizer object, or the merged AnnData written to a file, rather than constructing it again.

Every conversion builds the path of every candidate, for its notes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The notes of a result read the path of its best answer (:doc:`notes`), so a conversion builds the explained path of
every candidate whether or not ``explain`` was asked, and leaves it out of the result where it was not (the answer is
the same); the paths and the look-ups of names that the notes make take a large part of a conversion's time
(:doc:`performance`, what deciding an answer costs). The notes cannot be switched off: a row without its notes would
hide what a reader must weigh.

Threads share a graph but do not convert in parallel
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A loaded graph is only read by conversions, so several threads can use one :py:class:`idtrack.API`, but Python's
interpreter lock lets one convert at a time: several threads take longer than one thread for the same batch. To
convert in parallel, use processes (each loads the graph: :doc:`performance` gives its memory).

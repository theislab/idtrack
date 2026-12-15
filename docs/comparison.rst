.. _comparison:

=======================
IDTrack and Other Tools
=======================

Which tool answers which question about gene identifiers, and how often it is right, measured: the benchmark
repository `idtrack-reproducibility <https://github.com/theislab/idtrack-reproducibility>`_ asked the tools people use
for these questions the same lines IDTrack answers, judged every answer by the same truth and the same scorer, and
read a sample of every disagreement with IDTrack (its family G, ``docs/families/g.md``). Every number below is copied
from its published tables: ``results/g/v0.2.0/all/``, its table of known limitations
(``results/limitations/limitations.tsv``) and, for retired gene ids beside Ensembl's own service, its experiment
``tools`` (``docs/experiments/tools.md``). IDTrack's answers in them are those of this version: on its graphs of
Ensembl 115 for the five tasks, where the benchmarks' questions end, and on its graph of 116 for the retired gene ids.


The questions and the lines
---------------------------

Five tasks, each a kind of question a user asks of a list of identifiers:

* **a**: an Ensembl id of an earlier release to its gene at release 115;
* **b**: an Ensembl id at its own release;
* **c**: a symbol or name, at the release it was read at or without a release;
* **d**: a previous symbol, an alias or a synonym;
* **e**: an external identifier: an NCBI gene id, a RefSeq or a UniProt accession.

The lines are seeded samples of the benchmarks' families of IDTrack (their published lines, with the truth they hold):
per organism and family up to 10,000 lines asked of each web service and up to 100,000 of each local tool. A tool is
asked a line only where it can pose it (its organisms, tasks and releases); every other line is ``not_supported`` and
stays out of its rate. A tool that answers at another release than 115 is judged only on the lines whose truth is the
same at its release as at 115 (the rule of equal truth: it leaves out at most 4.4 % of a tool's posed lines). A tool is
asked an identifier without its version (``.<n>``), as none of them documents versioned input; IDTrack is asked the
line as it stands.

A **rate** is right / (right + wrong + error), the lines the truth cannot decide set apart, by the exact test: an answer
is right when it is exactly the truth's genes (compared without versions). A tool's answer is the one set its documented
call returns; IDTrack's answer is ``result.targets("best")``, what a conversion returns by default (a tie gives every
gene of the tie). Beside it stands IDTrack's listing, ``result.targets("all")``, every gene a statement names, by the
same test, and the published tables also judge every answer by the lenient test (right when it is a non-empty part of
the truth's genes, or nothing where the truth is nothing). IDTrack's rates are on the same lines as the tool's.


The tools
---------

Each tool was asked once, on 2026-11-24 and 25 (the local packages at the versions named), as its own documentation
says, with its best settings for the question; every answer is scored from the responses as they were stored then.

.. list-table::
    :header-rows: 1
    :widths: 24 30 16 16 14

    * - Tool
      - Asked
      - Answers at release
      - Organisms
      - Tasks
    * - Ensembl REST
      - ``archive/id``, ``xrefs/symbol``, ``lookup/symbol``
      - 116 (its only one)
      - all five
      - a, b, c, d, e
    * - BioMart
      - martservice queries of the archive of the line's release
      - 105 to 116
      - all five
      - b, c, d, e
    * - g:Profiler g:Convert
      - ``e114_eg62_p19`` and its archives e94 to e113
      - 114 (archives at theirs)
      - all five
      - b, c, d, e
    * - MyGene.info
      - builds 20261117 (2026-11-24) and 20261122 (2026-11-25)
      - 116
      - all five
      - b, c, d, e
    * - HGNC REST
      - symbol, previous symbol, alias (the multi-symbol checker's order); NCBI, RefSeq and UniProt ids
      - current (judged at 116)
      - human
      - c, d, e
    * - UniProt ID mapping
      - release 2026_04
      - judged at 116
      - all five
      - e
    * - BridgeDb web service
      - Ensembl 111 data
      - 111
      - pig, mouse, human, rhesus
      - b, c (human), e
    * - gget 0.30.8 ``info``
      - Ensembl REST
      - 116
      - all five
      - b
    * - pyensembl 2.38.0
      - Ensembl's GTF of the release
      - 115 and each line's release
      - all five
      - b, c
    * - EnsDb 113 (ensembldb 2.34.0)
      - AnnotationHub's EnsDb of Ensembl 113
      - 113
      - all five
      - b, c, e
    * - org.*.eg.db 3.22.0
      - ``mapIds`` (SYMBOL, ALIAS, ENTREZID, REFSEQ, UNIPROT to ENSEMBL)
      - judged at 115
      - human, mouse, rhesus
      - c, d, e
    * - NCBI's files
      - ``gene_info``, ``gene_history``, ``gene2ensembl``, ``gene2refseq``
      - judged at 116
      - all five
      - c, d, e
    * - limma 3.68.5
      - ``alias2SymbolTable``, then org.*.eg.db
      - judged at 115
      - human, mouse
      - c, d
    * - HGNChelper 0.8.16
      - ``checkGeneSymbols`` (its map of 2026-11-01), then org.*.eg.db
      - judged at 115
      - human, mouse
      - c, d
    * - Seurat 5.5.1
      - ``UpdateSymbolList`` (HGNC), then org.Hs.eg.db
      - judged at 116
      - human
      - c, d

Not run: Ensembl's ID History Converter (its web page answers only a browser that runs JavaScript, and its Perl route
needs Ensembl's MySQL servers), BED (a Neo4j server), bioDBnet (its documentation could not be read); pybiomart and
biomaRt send BioMart's own query and are scored as BioMart.


The rates
---------

Each cell is the tool's rate / the rate of IDTrack's answer / the rate of IDTrack's listing on the same lines, in per
cent, with the number of lines (a dash where the tool does not pose the task for the organism).

Only Ensembl REST (``archive/id``) and IDTrack pose task a, 44 to 47 % of the lines asked of the web services. On
Ensembl ids at their own release (task b) most tools are right on every line, and so is IDTrack's answer (its listing
on 99.9 % of them or more). On symbols (c), previous symbols and aliases (d) and external identifiers (e) no tool's rate
reaches that of IDTrack's answer, or that of its listing, on the same lines in any organism.

**a: an old Ensembl id to its gene at 115**

.. list-table::
    :header-rows: 1
    :widths: 25 15 15 15 15 15

    * - Tool
      - Pig
      - Mouse
      - Human
      - Rhesus
      - Cynomolgus
    * - Ensembl REST
      - 74 / 100 / 93 (18,827)
      - 92 / 99 / 95 (18,278)
      - 94 / 99 / 94 (18,521)
      - 82 / 100 / 97 (18,494)
      - 100 / 100 / 98 (17,772)

**b: an Ensembl id at its own release**

.. list-table::
    :header-rows: 1
    :widths: 25 15 15 15 15 15

    * - Tool
      - Pig
      - Mouse
      - Human
      - Rhesus
      - Cynomolgus
    * - Ensembl REST
      - 100 / 100 / 100 (1,173)
      - 100 / 100 / 100 (1,721)
      - 100 / 100 / 100 (1,478)
      - 100 / 100 / 100 (1,506)
      - 100 / 100 / 100 (2,228)
    * - BioMart
      - 100 / 100 / 100 (1,173)
      - 100 / 100 / 100 (1,721)
      - 100 / 100 / 100 (1,478)
      - 100 / 100 / 100 (1,506)
      - 100 / 100 / 100 (2,228)
    * - g:Profiler
      - 100 / 100 / 100 (1,173)
      - 100 / 100 / 100 (1,721)
      - 90 / 100 / 100 (1,478)
      - 100 / 100 / 100 (1,506)
      - 100 / 100 / 100 (2,228)
    * - MyGene.info
      - 98 / 100 / 100 (1,173)
      - 100 / 100 / 100 (1,721)
      - 100 / 100 / 100 (1,478)
      - 99 / 100 / 100 (1,506)
      - 100 / 100 / 100 (2,228)
    * - BridgeDb
      - 93 / 100 / 100 (1,172)
      - 100 / 100 / 100 (1,499)
      - 91 / 100 / 100 (1,285)
      - 99 / 100 / 100 (1,506)
      - –
    * - gget
      - 100 / 100 / 100 (1,173)
      - 100 / 100 / 100 (1,721)
      - 100 / 100 / 100 (1,478)
      - 100 / 100 / 100 (1,506)
      - 100 / 100 / 100 (2,228)
    * - pyensembl
      - 100 / 100 / 100 (8,595)
      - 100 / 100 / 100 (13,223)
      - 100 / 100 / 100 (13,934)
      - 100 / 100 / 100 (9,863)
      - 100 / 100 / 100 (13,124)
    * - EnsDb 113
      - 100 / 100 / 100 (8,595)
      - 100 / 100 / 100 (13,216)
      - 100 / 100 / 100 (13,921)
      - 100 / 100 / 100 (9,863)
      - 100 / 100 / 100 (13,124)

**c: a symbol or name**

.. list-table::
    :header-rows: 1
    :widths: 25 15 15 15 15 15

    * - Tool
      - Pig
      - Mouse
      - Human
      - Rhesus
      - Cynomolgus
    * - Ensembl REST
      - 94 / 99 / 99 (5,148)
      - 86 / 95 / 93 (4,699)
      - 67 / 90 / 93 (4,860)
      - 92 / 98 / 98 (5,054)
      - 93 / 100 / 99 (6,320)
    * - Ensembl REST ``lookup/symbol``
      - 89 / 99 / 99 (5,148)
      - 78 / 95 / 93 (4,699)
      - 65 / 90 / 93 (4,860)
      - 86 / 98 / 98 (5,054)
      - 81 / 100 / 99 (6,320)
    * - BioMart
      - 90 / 99 / 99 (5,468)
      - 86 / 95 / 93 (4,877)
      - 71 / 90 / 93 (4,955)
      - 87 / 98 / 99 (5,412)
      - 88 / 99 / 99 (6,677)
    * - g:Profiler
      - 92 / 99 / 99 (5,630)
      - 86 / 94 / 93 (4,874)
      - 68 / 91 / 94 (5,388)
      - 88 / 98 / 99 (5,659)
      - 92 / 99 / 99 (7,772)
    * - MyGene.info
      - 89 / 99 / 99 (5,176)
      - 84 / 95 / 93 (4,737)
      - 70 / 90 / 93 (4,904)
      - 83 / 98 / 98 (5,081)
      - 80 / 100 / 99 (6,342)
    * - HGNC
      - –
      - –
      - 67 / 90 / 93 (4,860)
      - –
      - –
    * - BridgeDb
      - –
      - –
      - 69 / 91 / 94 (4,720)
      - –
      - –
    * - pyensembl
      - 89 / 98 / 99 (76,333)
      - 86 / 92 / 91 (56,490)
      - 70 / 95 / 94 (59,406)
      - 86 / 98 / 99 (81,506)
      - 95 / 100 / 99 (83,390)
    * - EnsDb 113
      - 88 / 99 / 98 (63,584)
      - 80 / 96 / 91 (39,208)
      - 64 / 95 / 92 (43,353)
      - 82 / 99 / 98 (68,852)
      - 94 / 100 / 99 (73,354)
    * - org.*.eg.db
      - –
      - 58 / 96 / 91 (42,647)
      - 56 / 95 / 92 (43,592)
      - 74 / 99 / 98 (68,983)
      - –
    * - NCBI's files
      - 28 / 99 / 98 (61,635)
      - 58 / 96 / 91 (42,461)
      - 59 / 95 / 92 (43,460)
      - 74 / 99 / 98 (64,161)
      - 67 / 100 / 99 (71,826)
    * - limma
      - –
      - 60 / 96 / 91 (42,647)
      - 57 / 95 / 92 (43,592)
      - –
      - –
    * - HGNChelper
      - –
      - 59 / 96 / 91 (42,647)
      - 57 / 95 / 92 (43,592)
      - –
      - –
    * - Seurat
      - –
      - –
      - 55 / 90 / 93 (4,904)
      - –
      - –

**d: a previous symbol, an alias or a synonym**

.. list-table::
    :header-rows: 1
    :widths: 25 15 15 15 15 15

    * - Tool
      - Pig
      - Mouse
      - Human
      - Rhesus
      - Cynomolgus
    * - Ensembl REST
      - 79 / 99 / 98 (2,374)
      - 90 / 100 / 99 (3,116)
      - 85 / 99 / 98 (3,011)
      - 82 / 100 / 99 (2,438)
      - 45 / 99 / 99 (1,323)
    * - Ensembl REST ``lookup/symbol``
      - 10 / 99 / 98 (2,374)
      - 15 / 100 / 99 (3,116)
      - 6 / 99 / 98 (3,011)
      - 12 / 100 / 99 (2,438)
      - 32 / 99 / 99 (1,323)
    * - BioMart
      - 73 / 100 / 99 (2,951)
      - 90 / 100 / 99 (3,383)
      - 91 / 99 / 98 (3,041)
      - 76 / 100 / 99 (2,478)
      - 35 / 99 / 99 (1,350)
    * - g:Profiler
      - 17 / 100 / 99 (2,964)
      - 15 / 100 / 99 (3,654)
      - 8 / 99 / 98 (3,530)
      - 16 / 100 / 100 (3,192)
      - 27 / 99 / 99 (1,618)
    * - MyGene.info
      - 92 / 99 / 98 (2,385)
      - 80 / 100 / 99 (3,130)
      - 73 / 99 / 98 (3,024)
      - 90 / 100 / 99 (2,442)
      - 72 / 99 / 99 (1,325)
    * - HGNC
      - –
      - –
      - 92 / 99 / 98 (3,011)
      - –
      - –
    * - org.*.eg.db
      - –
      - 80 / 100 / 99 (35,349)
      - 68 / 99 / 98 (33,844)
      - –
      - –
    * - NCBI's files
      - 10 / 99 / 98 (10,130)
      - 82 / 100 / 99 (35,287)
      - 71 / 99 / 98 (33,715)
      - 78 / 99 / 99 (6,588)
      - 49 / 99 / 98 (3,434)
    * - limma
      - –
      - 80 / 100 / 99 (35,349)
      - 67 / 99 / 98 (33,844)
      - –
      - –
    * - HGNChelper
      - –
      - 32 / 100 / 99 (35,349)
      - 82 / 99 / 98 (33,844)
      - –
      - –
    * - Seurat
      - –
      - –
      - 38 / 99 / 98 (3,025)
      - –
      - –

**e: an external identifier**

.. list-table::
    :header-rows: 1
    :widths: 25 15 15 15 15 15

    * - Tool
      - Pig
      - Mouse
      - Human
      - Rhesus
      - Cynomolgus
    * - Ensembl REST
      - 68 / 100 / 99 (8,200)
      - 69 / 100 / 99 (8,432)
      - 61 / 100 / 98 (7,778)
      - 69 / 100 / 99 (8,298)
      - 69 / 100 / 99 (7,389)
    * - BioMart
      - 70 / 100 / 99 (8,908)
      - 70 / 100 / 99 (8,879)
      - 66 / 100 / 99 (8,045)
      - 70 / 100 / 99 (8,444)
      - 72 / 100 / 99 (8,476)
    * - g:Profiler
      - 73 / 100 / 99 (9,482)
      - 73 / 100 / 99 (9,642)
      - 69 / 100 / 99 (8,941)
      - 73 / 100 / 99 (9,588)
      - 74 / 100 / 99 (9,084)
    * - MyGene.info
      - 51 / 100 / 99 (8,200)
      - 69 / 100 / 99 (8,432)
      - 63 / 100 / 98 (7,778)
      - 53 / 100 / 99 (8,298)
      - 55 / 100 / 99 (7,389)
    * - HGNC
      - –
      - –
      - 40 / 100 / 98 (7,778)
      - –
      - –
    * - UniProt
      - 65 / 100 / 99 (3,831)
      - 48 / 100 / 99 (4,226)
      - 74 / 100 / 99 (4,313)
      - 78 / 100 / 99 (3,641)
      - 75 / 100 / 99 (3,812)
    * - BridgeDb
      - 71 / 100 / 99 (7,796)
      - 67 / 100 / 99 (7,936)
      - 68 / 100 / 98 (7,626)
      - 68 / 100 / 99 (8,294)
      - –
    * - EnsDb 113
      - 81 / 100 / 99 (11,215)
      - 60 / 99 / 96 (13,580)
      - 58 / 100 / 95 (13,342)
      - 77 / 100 / 98 (11,994)
      - 76 / 100 / 99 (10,442)
    * - org.*.eg.db
      - –
      - 68 / 100 / 99 (83,657)
      - 57 / 100 / 98 (77,681)
      - 73 / 100 / 99 (82,129)
      - –
    * - NCBI's files
      - 40 / 100 / 99 (43,657)
      - 67 / 100 / 99 (40,655)
      - 63 / 100 / 98 (32,748)
      - 64 / 100 / 99 (44,196)
      - 57 / 100 / 99 (37,098)


Retired gene ids beside Ensembl's own service
---------------------------------------------

Ensembl REST's ``archive/id`` names an id's possible replacements at the release that retired it. Asked again for every
replacement that is not current, until each answer is current or has none, it walks Ensembl's record of gene events to
its end, as a patient user would. The benchmark repository's experiment ``tools`` sets this followed service beside the
service asked once and beside IDTrack on its graph of release 116, for the old human gene ids of task a: 9,659 lines
of 3,635 lineages (the half of the lines, drawn by lineage, that was held out until the analysis was fixed), each judged
by the exact test against Ensembl's record, the lines the truth cannot decide counted as not right:

.. list-table::
    :header-rows: 1
    :widths: 60 20 20

    * - Route
      - Right (%)
      - Lines right
    * - Ensembl REST ``archive/id``, followed to its end
      - 99.4
      - 9,597
    * - Ensembl REST ``archive/id``, asked once
      - 90.8
      - 8,775
    * - IDTrack with recorded links only (``inference=False``), its answer
      - 95.3
      - 9,209
    * - IDTrack with recorded links only, its listing
      - 91.2
      - 8,812
    * - IDTrack's default call (inferred links on), its answer
      - 88.6
      - 8,560

IDTrack with recorded links only is 4.0 points behind the followed service (95 % interval 3.2 to 5.0, by a bootstrap
over lineages). The gap is mostly lines the truth cannot decide: of the 3,508 lines whose gene record names no
successor, IDTrack answers 424 with a gene, 371 of them by the successor by transcripts, which IDTrack derives from
Ensembl's events of the gene's transcripts and translations (:doc:`glossary`); the truth leaves 417 of the 424 undetermined (a gene lies at the old id's place) and
judges 7 another gene. Where the truth decides, IDTrack is right on 99.7 % of the lines (9,209
of 9,234) and the followed service on 99.9 % (9,597 of 9,608). Weighted by how many retired human ids each line of
family A1 stands for (4,865 lines), IDTrack with recorded links only is right on 98.7 % and the followed service on
99.9 %, 1.2 points apart (0.9 to 1.6). IDTrack's default call answers with a gene also where Ensembl's records name
none (:ref:`limitation-bridges`): the truth leaves most of those undetermined, and 74 of the 9,659 lines are another
gene. These shares are on IDTrack's graph of 116 and count the undetermined lines as not right; the rates of task a
above, on its graphs of 115, set them apart.

The ID History Converter, which reads the same record, and Geneslator, whose database merges past releases into one
table, were not run: the experiment computes their documented readings from Ensembl's record and from Geneslator's
published database, and gives them there as readings, not as runs of the tools.


What the disagreements are
--------------------------

The rates are no ranking of the tools on what each is built for. Of every disagreement with IDTrack's answer, a seeded
sample of at most 200 lines per tool, task and organism was read, each from the stored responses and Ensembl's tables
of the release the tool answers at; a line where the tool is wrong falls in one of four groups:

* **not a question the tool claims**: the line asks a name, id or accession as an earlier release read it, and the tool
  reads today's tables (it claims no history); a synonym asked of a lookup that reads display names only; no answer
  where Ensembl's tables of the tool's release do not name the gene either;
* **right under another reading**: the tool names the gene its own authority gives (HGNC, MGI, NCBI, UniProt), a copy
  on a patch, a part of the truth's genes, a successor that Ensembl's history allows on a branch, another gene that the
  string also names at the tool's release, or an id that is no gene of the tool's release;
* **truly wrong**: another current gene by none of these readings, or no answer where Ensembl's tables of the tool's
  release name the truth's gene;
* **the service failed**: an error answer.

For Ensembl REST on tasks c, d and e, for BioMart, HGNC, UniProt, EnsDb and pyensembl, for g:Profiler and BridgeDb on
tasks c and e, for Seurat and HGNChelper on c, for ``lookup/symbol`` on d, and for the external identifiers (task e) of
every tool, the largest group of the wrong lines is questions the tool does not claim to answer (44 to 99 %), and
Ensembl REST's ``archive/id`` is right under another reading on all of its wrong lines read; the lines truly wrong are
the largest group for limma, org.*.eg.db, NCBI's files and MyGene.info on tasks c and d, for g:Profiler, HGNChelper and
Seurat on d, and on task b, where g:Profiler, BridgeDb and MyGene.info lack an Ensembl gene in their own database. The
shares are weighted back from the sample to all of a tool's disagreements of that task, every organism together:

.. list-table::
    :header-rows: 1
    :widths: 26 6 10 14 14 10 10

    * - Tool
      - Task
      - Wrong lines read
      - Not a question the tool claims (%)
      - Right under another reading (%)
      - Truly wrong (%)
      - The service failed (%)
    * - Ensembl REST
      - a
      - 206
      - 0
      - 100
      - 0
      - 0
    * - Ensembl REST
      - c
      - 456
      - 61
      - 30
      - 3
      - 7
    * - Ensembl REST
      - d
      - 645
      - 86
      - 14
      - 0
      - 0
    * - Ensembl REST
      - e
      - 506
      - 81
      - 17
      - 1
      - 0
    * - Ensembl REST ``lookup/symbol``
      - c
      - 545
      - 40
      - 43
      - 17
      - 0
    * - Ensembl REST ``lookup/symbol``
      - d
      - 769
      - 95
      - 0
      - 5
      - 0
    * - BioMart
      - c
      - 402
      - 66
      - 24
      - 10
      - 0
    * - BioMart
      - d
      - 666
      - 73
      - 6
      - 21
      - 0
    * - BioMart
      - e
      - 556
      - 85
      - 15
      - 0
      - 0
    * - g:Profiler
      - b
      - 142
      - 0
      - 0
      - 100
      - 0
    * - g:Profiler
      - c
      - 370
      - 62
      - 23
      - 14
      - 0
    * - g:Profiler
      - d
      - 760
      - 17
      - 1
      - 83
      - 0
    * - g:Profiler
      - e
      - 551
      - 86
      - 13
      - 1
      - 0
    * - MyGene.info
      - b
      - 42
      - 0
      - 0
      - 100
      - 0
    * - MyGene.info
      - c
      - 379
      - 36
      - 19
      - 46
      - 0
    * - MyGene.info
      - d
      - 719
      - 16
      - 25
      - 59
      - 0
    * - MyGene.info
      - e
      - 495
      - 70
      - 14
      - 15
      - 0
    * - HGNC
      - c
      - 84
      - 70
      - 29
      - 1
      - 0
    * - HGNC
      - d
      - 179
      - 58
      - 38
      - 4
      - 0
    * - HGNC
      - e
      - 140
      - 66
      - 1
      - 33
      - 0
    * - UniProt
      - e
      - 742
      - 90
      - 3
      - 8
      - 0
    * - BridgeDb
      - b
      - 215
      - 0
      - 0
      - 100
      - 0
    * - BridgeDb
      - c
      - 78
      - 63
      - 26
      - 12
      - 0
    * - BridgeDb
      - e
      - 455
      - 84
      - 13
      - 3
      - 0
    * - pyensembl
      - c
      - 224
      - 58
      - 31
      - 11
      - 0
    * - EnsDb 113
      - c
      - 233
      - 60
      - 23
      - 17
      - 0
    * - EnsDb 113
      - e
      - 438
      - 99
      - 1
      - 0
      - 0
    * - org.*.eg.db
      - c
      - 128
      - 27
      - 16
      - 57
      - 0
    * - org.*.eg.db
      - d
      - 95
      - 10
      - 10
      - 80
      - 0
    * - org.*.eg.db
      - e
      - 177
      - 80
      - 11
      - 9
      - 0
    * - NCBI's files
      - c
      - 317
      - 17
      - 35
      - 47
      - 0
    * - NCBI's files
      - d
      - 425
      - 10
      - 45
      - 45
      - 0
    * - NCBI's files
      - e
      - 357
      - 49
      - 29
      - 22
      - 0
    * - limma
      - c
      - 78
      - 37
      - 15
      - 48
      - 0
    * - limma
      - d
      - 104
      - 8
      - 22
      - 70
      - 0
    * - HGNChelper
      - c
      - 79
      - 44
      - 16
      - 40
      - 0
    * - HGNChelper
      - d
      - 132
      - 16
      - 4
      - 80
      - 0
    * - Seurat
      - c
      - 49
      - 51
      - 31
      - 18
      - 0
    * - Seurat
      - d
      - 147
      - 7
      - 5
      - 88
      - 0

What a tool is not built for, as the reading found it: Ensembl REST's ``archive/id`` names an id's possible
replacements at the release that retired it, one step of Ensembl's history, and does not follow them on (its wrong
lines of task a are almost all such steps); the services and packages read a name or an accession as their one release
reads it, so a line that asks for an earlier reading asks for history they do not claim; ``lookup/symbol`` reads
display names only; g:Profiler, BridgeDb and MyGene.info know an Ensembl gene only where their own database has it;
NCBI's files and MyGene.info give pig's NCBI genes the Ensembl genes of other pig breeds, not of the reference
assembly.


When another tool is the better choice
--------------------------------------

* **The current release.** The web services answer at Ensembl's current release (116 when they were asked) and at
  today's state of the authorities; a graph of IDTrack answers up to its snapshot release (116 for the graphs released
  with this version), and a later release needs a graph built to it.
* **Following one retired id.** Asked again for every replacement until the answer is current, Ensembl REST's
  ``archive/id`` reads Ensembl's record of gene events to its end and is right more often than IDTrack with recorded
  links only (above); IDTrack also answers through Ensembl's record of transcripts and translations where the gene
  record is silent, and its note ``transcript_record`` says so.
* **No graph to build.** A service or an annotation package answers at once; IDTrack needs its graph, fetched once or
  built once from Ensembl's tables in minutes to hours (:doc:`performance`).
* **Other databases and attributes.** BioMart, MyGene.info, g:Profiler and UniProt's ID mapping reach databases and
  attributes that a graph's selection of databases does not hold (:doc:`databases`); IDTrack converts only between the
  databases its graph holds.
* **The authority's own answer.** For today's official human symbol, HGNC is the authority, and NCBI's files are
  NCBI's own assignment of its gene ids; IDTrack answers by Ensembl's records, which can differ from the authority's
  file (:ref:`limitation-cross-references`).
* **Ensembl ids of one release.** Asked at their own release (task b), Ensembl REST, BioMart, gget, pyensembl and
  EnsDb are right on every line, as IDTrack is.

What IDTrack adds is history: an identifier, a name or an accession read as the release that wrote it read it, carried
to the target through Ensembl's own history, with the path that led there and a tie where the evidence cannot decide.


Where IDTrack was wrong on these lines
--------------------------------------

Of the sampled lines where IDTrack's answer is wrong by the exact test (1,577: pig 182, mouse 490, human 641, rhesus
192, cynomolgus 72), each is classed by its cause in the benchmarks' runs and that cause's row of the known-limitations
table; a line with no cause there is classed by its explained path once that path is read, and until then by what the
answer is:

.. list-table::
    :header-rows: 1
    :widths: 62 10 28

    * - Cause
      - Lines
      - Where stated
    * - A bridge where Ensembl's history gives the id no successor, to a gene away from the old place
      - 254
      - :ref:`limitation-bridges`
    * - A name of several genes: the answer is the gene more sources name, the others are in the listing
      - 167
      - :ref:`concept-ranking`
    * - A symbol matched only in another letter case
      - 89
      - :ref:`limitation-case`
    * - A string that another database or another name source also gives a gene, an Rfam family label
      - 78
      - :ref:`limitation-other-sources`
    * - A name read at an old release whose genes' history ends, answered through a bridge
      - 47
      - :ref:`limitation-bridges`, :ref:`limitation-assembly-mapping`
    * - Two genes with one string in two letter cases
      - 7
      - :ref:`limitation-spellings`
    * - A number read in another numbering scheme
      - 6
      - :ref:`limitation-numbers`
    * - A name that is an identifier of a database the graph does not hold
      - 6
      - :ref:`limitation-databases`
    * - An NCBI gene id that NCBI retired and Ensembl keeps as a synonym
      - 3
      - :ref:`limitation-cross-references`
    * - An accession's version read where Ensembl attached it
      - 2
      - :ref:`reading-accession-versions`
    * - A string that stands for a missing value, refused
      - 1
      - :ref:`reading-cleaning`
    * - A UniProt isoform answered otherwise than a rule the benchmark records as decided for IDTrack
      - 1
      - the benchmark repository
    * - The benchmark's truth: a string read at an earlier release than the one IDTrack reads it at
      - 2
      - not IDTrack's
    * - Not read yet: another gene (739), a gene where the truth names none (168), the gene of the reference sequence
        where the truth's answer holds copies on patches or haplotypes (7)
      - 914
      - the benchmark repository

So 660 of the 1,577 lines are a limitation stated on these pages, 1 is a rule of the benchmark's own, 2 are the
benchmark's truth, and 914 have no cause in the benchmarks' runs and no explained path read yet; the benchmark
repository's known-limitations table gives each cause's lines per organism.


The limits of the comparison
----------------------------

* Each service was asked on one date (2026-11-24 and 25); the services change on their own rhythm.
* BioMart's archives of releases 105 and 108 to 112 answered HTTP 500 on those dates: their lines are counted as not
  answered (pig 34, 263 and 247 lines of tasks c, d and e; mouse 40, 275, 306; human 61, 507, 457; rhesus 84, 717,
  558; cynomolgus 363, 351, 458), never as wrong.
* The truth reads Ensembl's tables of 115, or of the tool's release by the rule of equal truth: a tool built on
  another authority (NCBI, HGNC, UniProt) is right by that authority where the reading says so, and still counted
  wrong in its rate.
* NCBI's files and the org.*.eg.db packages name no Ensembl release; they are judged at 116 and 115.
* The reading is a seeded sample of at most 200 lines per tool, task and organism, its shares weighted back to every
  disagreement; a group is what Ensembl's tables show, not a statement of a tool's intent.
* IDTrack's answers to the five tasks are those of this version on its graphs of release 115, where the benchmarks'
  questions end; the services answered at their own releases (116 for Ensembl REST).

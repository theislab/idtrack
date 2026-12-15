.. _organisms:

=========
Organisms
=========

Which organisms IDTrack supports, how their genome assemblies are named, how an organism is named in a call, and how
another organism is added.


Supported organisms
-------------------

IDTrack supports the following organisms. Each is declared once, in the organism table
:py:data:`idtrack.organisms.ORGANISM_TABLE`, and ships a default external-database configuration
(``idtrack/default_config/<organism>_externals_modified.yml``).

.. list-table::
    :header-rows: 1
    :widths: 18 22 40 20

    * - Organism
      - Name or short name
      - Assemblies (key: name, Ensembl releases)
      - Symbol databases
    * - Human
      - ``"homo_sapiens"`` or ``"human"`` (taxon 9606)
      - 38: GRCh38, 76+; 37: GRCh37, 55+ (maintained beside GRCh38 from 76); 36: NCBI36, 48-54
      - HGNC Symbol
    * - Mouse
      - ``"mus_musculus"`` or ``"mouse"`` (taxon 10090)
      - 39: GRCm39, 103+; 38: GRCm38, 68-102; 37: NCBIM37, 48-67
      - MGI Symbol
    * - Pig
      - ``"sus_scrofa"`` or ``"pig"`` (taxon 9823)
      - 111: Sscrofa11.1, 90+; 102: Sscrofa10.2, 67-89; 9: Sscrofa9, 56-66
      - VGNC Symbol, HGNC Symbol
    * - Rhesus macaque
      - ``"macaca_mulatta"`` or ``"rhesus"`` (taxon 9544)
      - 10: Mmul_10, 98+; 801: Mmul_8.0.1, 86-97; 1: MMUL_1, 48-85
      - VGNC Symbol, HGNC Symbol
    * - Cynomolgus macaque
      - ``"macaca_fascicularis"`` or ``"cynomolgus"`` (taxon 9541)
      - 6: Macaca_fascicularis_6.0, 103+; 5: Macaca_fascicularis_5.0, 91-102
      - VGNC Symbol, HGNC Symbol
    * - Rat
      - ``"rattus_norvegicus"`` or ``"rat"`` (taxon 10116)
      - 1: GRCr8, 114+; 72: mRatBN7.2, 105-113; 6: Rnor_6.0, 80-104; 5: Rnor_5.0, 70-79; 34: RGSC3.4, 48-69
      - RGD Symbol
    * - Zebrafish
      - ``"danio_rerio"`` or ``"zebrafish"`` (taxon 7955)
      - 11: GRCz11, 92+; 10: GRCz10, 80-91; 9: Zv9, 60-79; 8: Zv8, 54-59; 7: Zv7 (``ZFISH7``), 48-53
      - ZFIN
    * - Common marmoset
      - ``"callithrix_jacchus"`` or ``"marmoset"`` (taxon 9483)
      - 1: mCalJac1.pat.X, 105+; 275486: ASM275486v1, 92-104; 321: C_jacchus3.2.1, 58-91; 3: calJac3, 56-57
      - VGNC Symbol, HGNC Symbol
    * - Chimpanzee
      - ``"pan_troglodytes"`` or ``"chimpanzee"`` (taxon 9598)
      - 3: Pan_tro_3.0, 91+; 214: CHIMP2.1.4, 65-90; 21: CHIMP2.1, 48-64
      - VGNC Symbol, HGNC Symbol
    * - Gorilla
      - ``"gorilla_gorilla"`` or ``"gorilla"`` (taxon 9595)
      - 4: gorGor4, 91+; 31: gorGor3.1, 64-90; 3: gorGor3, 57-63; 1: gorGor1, 52-56
      - HGNC Symbol
    * - Rabbit
      - ``"oryctolagus_cuniculus"`` or ``"rabbit"`` (taxon 9986)
      - 2: OryCun2.0, 60+ (``oryCun2``, code 3, at 60-72); 257: oryCun2, 57-59; 1: RABBIT, 48-56
      - HGNC Symbol
    * - Grey mouse lemur
      - ``"microcebus_murinus"`` or ``"mouse lemur"`` (taxon 30608)
      - 3: Mmur_3.0, 91+; 20: Mmur_2.0, 86-90; 1: micMur1, 48-85
      - VGNC Symbol, HGNC Symbol

The releases are Ensembl's numbered releases; Ensembl published release 48 in December 2007, 91 in December 2017 and
116 in June 2026, and :doc:`releases` dates every one.

The **key** of an assembly is what IDTrack uses everywhere (the ``assembly`` argument of
:py:class:`idtrack.build.DatabaseManager`, labels such as ``assembly_801_ensembl_gene``, the table folders
``idtrack_tables/<organism>_assembly-<key>/``, the graph file names and the assembly keys of the externals YAML). It is
Ensembl's code of the assembly's newest core databases, ``<organism>_core_<release>_<code>``, wherever that is
unambiguous. Where Ensembl gives one code to two assemblies, the later keeps the code as its key and IDTrack tells them
apart by release; the earlier is keyed by the number in its name where no other assembly of the organism has it, and
otherwise by its code followed by its first release: rhesus ``macaca_mulatta_core_<release>_10`` is MMUL_1 (key ``1``)
up to release 85 and Mmul_10 (key ``10``) from 98; marmoset ``callithrix_jacchus_core_<release>_1`` is ASM275486v1 (key
``275486``) at 92 to 104 and mCalJac1.pat.X (key ``1``) from 105; rabbit ``oryctolagus_cuniculus_core_<release>_2`` is
oryCun2 on scaffolds (key ``257``) at 57 to 59 and OryCun2.0 on chromosomes (key ``2``) from 73. One assembly is one
genome in one system of coordinates (the genes that keep their ids keep their sequence regions and bases), whatever code
and name Ensembl filed it under: rabbit's OryCun2.0, GenBank GCA_000003625.1, is ``_3`` named oryCun2 at releases 60 to
72 and ``_2`` named OryCun2.0 from 73, one entry (key ``2``) whose ``Filings`` say so, and from 72 to 73 its genes keep
their places. From 59 to 60 every rabbit gene moved from one of Ensembl's scaffolds onto a chromosome, so the scaffold
releases are an assembly of their own; no mapping between them is published, and a bridge across 59 to 60 compares the
places of two genes by the names of their sequence regions alone (:ref:`limitation-assembly-mapping`). No other organism
has one genome under two codes: at its other changes of assembly, few of the genes that keep their ids keep their place
(their sequence region, first and last base and strand at the last release of one assembly and the first of the next).
This counts them on the graphs of the twelve organisms:

.. literalinclude:: examples/organisms/01_places_kept.py
    :language: python

.. literalinclude:: examples/organisms/01_places_kept.out
    :language: text

Releases before 48 are not available in IDTrack. Except for human (GRCh37 and GRCh38 overlap), every organism has one
assembly per release; which assembly serves a release, and how a graph links the assemblies through Ensembl's history,
is :ref:`concept-releases-assemblies`.

An organism is named in one of three ways, by where it is asked for:

* :py:meth:`idtrack.API.build`, :py:meth:`idtrack.API.graph_path` and :py:meth:`idtrack.API.database_manager` take the
  organism's Ensembl production name only (``"homo_sapiens"``; :py:func:`idtrack.organisms.check_organism`).
* The command line, :py:meth:`idtrack.API.open`, :py:meth:`idtrack.API.fetch` and the names of graphs (:doc:`graphs`)
  also take the production name with spaces or capitals (``"Macaca mulatta"``) and the short names of the table above
  (``"human"``, ``"mouse lemur"``), without the network (:py:func:`idtrack.organisms.resolve_organism`).
* :py:meth:`idtrack.API.ensembl_organism` and the ``organism`` of :py:class:`idtrack.harmonize.HarmonizeFeatures` also
  take the names of the table's assemblies (``"GRCm38"``) without the network, and, from Ensembl's species list over
  the network, taxon ids (``9606``) and Ensembl's other names of a species. A short name declared for an organism wins
  over Ensembl's other species of that common name (``"pig"`` is ``sus_scrofa``, not one of the pig breeds that Ensembl
  also lists); another common name that several Ensembl species share raises an error listing the candidates.

The second and third ways match names without letter case.

The symbol databases (:py:data:`idtrack.organisms.SYMBOL_DATABASES`) are the default final database of
:py:class:`idtrack.harmonize.HarmonizeFeatures` (the first one) and the ones to try for gene symbols. In current
Ensembl, macaque genes carry mostly VGNC symbols on the newest assemblies and HGNC symbols on earlier ones, and
cynomolgus 6.0 has few symbols of either kind. Marmoset, chimpanzee and mouse lemur genes carry VGNC symbols on their
newest assemblies and HGNC symbols, gorilla and rabbit genes HGNC symbols only. Rat genes carry RGD's symbols and
zebrafish genes ZFIN's; the HGNC symbols that Ensembl also links to mouse, rat and zebrafish genes, and the MGI symbols
it links to rat genes, are not selected (:doc:`databases`). Ensembl's tables of marmoset release 105, the first release
of mCalJac1.pat.X, hold no cross references at all, so a marmoset graph holds no symbol or other external identifier at
that release (:ref:`limitation-no-cross-references`).

Release 116 gives one organism far fewer symbols and another many more. Ensembl links HGNC symbols to 483 rabbit genes
at 116, where it linked them to 13,091 at 115, and to 10,589 gorilla genes, where it linked them to 1,959; HGNC is
rabbit's only symbol database, so a rabbit gene converted to ``HGNC Symbol`` at 116 has mostly none (``no_target``, with
the note ``target_at_other_releases``): convert to 115 for rabbit's symbols. Zebrafish genes keep ZFIN's symbols at 116;
the HGNC symbols Ensembl linked to them up to 115, which the shipped selection does not hold, are gone. The genes that
carry a symbol of each symbol database at 115 and 116:

.. literalinclude:: examples/organisms/02_symbols.py
    :language: python

.. literalinclude:: examples/organisms/02_symbols.out
    :language: text

``idtrack fetch`` downloads the graph of every organism of this page by name (:doc:`graphs`); a graph is built
(``idtrack build rat 116``; :doc:`performance` gives each organism's cost) for another snapshot release or for an
externals selection of one's own. The benchmark repository's families judge the answers of human, mouse, pig and the
two macaques. For the other seven organisms this version gives, beside the judgement of inferred answers below, the
build's own guarantees (the build from Ensembl's tables
and the build with the derived tables stored give one content digest, and the graph's self-tests against Ensembl's
tables hold, as ``idtrack verify --tables`` checks them), and the places named above where release 116 or an earlier
one gives few names or none: rabbit's HGNC symbols at 116, zebrafish's HGNC symbols, and marmoset's release 105.

.. _organisms-inferred:

**Where inferred answers were judged.** Where Ensembl's record names no successor, IDTrack's inferred links (the gene
at the identical place, a link through a shared identifier: :ref:`concept-bridges`) answer, and how often they are
right differs by organism. The benchmark repository's experiment ``sequence`` aligns a retired gene's transcripts to
the genome of release 116 and, where the old sequence names one gene there, judges IDTrack's inferred answers by it.
The rules were developed on human, mouse, pig and the two macaques (their sizes are of the half of the ids held out
until this version was frozen); six organisms were never used to set a rule (every id of theirs is held out), and
zebrafish was held out for the rules of place. An organism is judged only where the instrument's controls pass its
gates, and a share holds where its 95 % interval lies at or above 90 %, and fails where it lies below:

.. list-table::
    :header-rows: 1
    :widths: 24 28 48

    * - Organism
      - Inferred answers exactly the sequence's gene
      - Judged
    * - Human
      - 97.0 % (96.2 to 97.7)
      - developed on
    * - Mouse
      - 96.8 % (95.9 to 97.6)
      - developed on
    * - Pig
      - 93.2 % (91.4 to 94.7)
      - developed on
    * - Rhesus
      - 95.9 % (94.8 to 97.1)
      - developed on
    * - Cynomolgus
      - 97.6 % (95.1 to 99.6)
      - developed on
    * - Chimpanzee
      - 92.8 % (91.2 to 94.4)
      - holds
    * - Mouse lemur
      - 93.2 % (92.1 to 94.2)
      - holds
    * - Gorilla
      - 79.0 % (75.9 to 82.0)
      - fails
    * - Rat
      - 86.4 % (84.4 to 88.3)
      - not judged (the controls' sensitivity, 84.4 %, is under the gate of 85 %)
    * - Rabbit
      - 87.9 % (84.3 to 91.3)
      - not judged (at the step from release 56 to 57 the controls' gene models lie on scaffolds that the genome
        aligned to does not name, and the sensitivity there is 0)
    * - Marmoset
      - 68.1 % (64.8 to 71.7)
      - not judged (the controls' sensitivity, 83.6 %, is under the gate of 85 %)
    * - Zebrafish
      - 89.7 % (88.4 to 91.0)
      - held out for the rules of place

In gorilla and marmoset many inferred answers are ties: 19.9 % of gorilla's and 29.7 % of marmoset's, nearly all of
them holding the sequence's gene (145 of 146, and 1,717 of 1,831), and a tie counts as not exactly right. Counted over
every retired id whose record names no successor and whose sequence names one gene, a user of gorilla receives exactly
that gene for 13.0 %, a tie that holds it for 3.2 %, another answer for 0.2 % and nothing for 83.5 %; of marmoset,
21.7 %, 8.4 %, 2.8 % and 67.2 %. Beyond the five organisms of development, read an inferred answer with its notes, or
convert with ``inference=False`` (:ref:`limitations`).

IDTrack reads Ensembl ids with their versions: an organism whose Ensembl ids carry no versions is not supported (a
graph build refuses it with an error that says so). The ids of every organism above carry versions at every release
of its window.


.. _adding-an-organism:

Adding an organism
------------------

An organism is declared in one place, the organism table ``ORGANISM_TABLE`` in ``idtrack/organisms.py``
(:py:data:`idtrack.organisms.ORGANISM_TABLE`); everything else (supported organisms, assembly labels, assembly
priorities) is derived from it. The recipe, for a contributor with a clone of the repository (:doc:`contributing`):

1. **Establish the assemblies.** List the organism's core databases in Ensembl's dump listings
   (``https://ftp.ensembl.org/pub/release-<n>/mysql/``): each is named
   ``<organism>_core_<release>_<code>[patch letter]``. Read each assembly's name from the ``meta`` table
   (``assembly.default``) and note the first and last release of each code. Check that every release has one
   assembly (a clean handoff) or note where two overlap (as human GRCh37 and GRCh38 do).

2. **Write the table entry.** One entry per assembly, keyed by an integer that is unique within the organism:

   .. code-block:: python

       "macaca_mulatta": {
           10: {"Name": "Mmul_10", "Ports": [3306, 5306], "Priority": 1, "ReleaseRange": [98, None]},
           801: {"Name": "Mmul_8.0.1", "Ports": [3306, 5306], "Priority": 2, "ReleaseRange": [86, 97]},
           1: {"Name": "MMUL_1", "DbSuffix": "10", "Ports": [3306, 5306], "Priority": 3, "ReleaseRange": [48, 85]},
       },

   The key equals Ensembl's code where that is unambiguous. Where Ensembl reuses a code for two assemblies of
   the organism (rhesus ``_10`` is MMUL_1 up to 85 and Mmul_10 from 98), the earlier assembly gets its own key
   (the number in its name, or its code followed by its first release) and names the shared code in
   ``DbSuffix``; two entries never have one code at the same release. Where Ensembl filed one assembly under
   another code or name at some of its releases, ``Filings`` lists them, e.g. rabbit's
   ``"Filings": [{"ReleaseRange": [60, 72], "DbSuffix": "3", "Name": "oryCun2"}]``; the entry's own ``DbSuffix``
   and ``Name`` hold at its other releases. Two runs of core databases are one assembly where the genes that keep
   their ids keep their sequence regions and bases (:py:func:`idtrack.organisms.filings`). ``Ports`` are the
   public MySQL ports in preference order (3306 and 5306 serve release 48 onwards; 3337 is the GRCh37 archive
   and may be listed for human GRCh37 only, see :py:attr:`idtrack.settings.EnsemblSettings.mysql_port_assembly`);
   ``Priority`` 1 is the preferred, newest assembly. Add the organism's symbol databases to ``SYMBOL_DATABASES``
   (e.g. ``("VGNC Symbol", "HGNC Symbol")``) and its short names to ``ALIASES`` (lower case, unique across
   organisms, e.g. ``("rhesus",)``). The table is validated at import. IDTrack reads Ensembl ids with versions: an organism whose ids
   carry no versions is not supported.

3. **Try it without editing the package.** ``idtrack.organisms.register_organism(name, assemblies,
   symbol_databases, aliases)`` adds the same entry for the running Python session, validates it, and recomputes
   everything derived from the table.

4. **Make the externals files.** Add the organism's allowlist to ``DEFAULT_EXTERNALS`` in
   ``idtrack/build/default_externals.py`` (and to the tutorial on the externals configuration,
   :doc:`_notebooks/07_externals_configuration`), and the databases the graph holds as records of its genes (its symbol
   committee's record ids, UniProt's isoforms) to ``DEFAULT_RECORDS``. Then ``tools/make_externals.py``
   (``tools/README.md``) writes both files of the organism from Ensembl's tables: the template,
   ``<organism>_externals_template.yml``, every database over every release and form
   (``DatabaseManager.create_database_content`` and ``ExternalDatabases.create_template_yaml`` of
   :py:mod:`idtrack.build`; :doc:`databases`), and the shipped selection, ``<organism>_externals_modified.yml``, the
   template with the allowlist and the records applied (:py:func:`idtrack.build.default_externals.apply_allowlist`);
   copy them into ``idtrack/default_config/``. After a change of an allowlist alone, this writes the selection again
   from the shipped template, from the root of the repository:

   .. code-block:: python

       import yaml

       from idtrack.build.default_externals import DEFAULT_EXTERNALS, apply_allowlist
       from idtrack.build.externals import write_externals_yaml

       organism = "macaca_mulatta"
       folder = "idtrack/default_config"
       with open(f"{folder}/{organism}_externals_template.yml") as handle:
           template = yaml.safe_load(handle)
       modified, enabled, absent = apply_allowlist(template, organism, DEFAULT_EXTERNALS[organism])
       write_externals_yaml(modified, f"{folder}/{organism}_externals_modified.yml")

   The unit tests check that every shipped modified file is what this code writes, byte for byte. Both files are
   shipped: the template is the list of every database a user can select from (the tutorial on the externals
   configuration builds other selections from it). When Ensembl publishes a new release,
   ``tools/make_externals.py --last-release <release>`` writes both files again with it (``tools/README.md``).

5. **Teach the tests.** Add a row per assembly to ``EXPECTED_RANGES`` in
   ``tests/integration/test_ensembl_ftp_fallback.py``, the organism's entries (names, codes, release ranges) to
   ``tests/unit/test_organism_table.py``, its preferred assembly to ``tests/unit/test_vocabulary_and_settings.py`` and
   the name of its allowlist in the tutorial on the externals configuration to
   ``tests/unit/test_external_databases.py``. The unit tests check the
   table, the allowlist and the shipped files; the live tests check releases over HTTPS, and ports and assembly names
   where MySQL is reachable.

6. **Document it.** Add the organism to the table of this page and to the tutorials that list organisms.

7. **Validate and submit.** Build a small graph across each assembly handoff, convert known identifiers, and
   open a pull request with the table entry, the externals files, the tests and the docs.

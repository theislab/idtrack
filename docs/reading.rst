.. _reading:

=========================
How an Identifier Is Read
=========================

Before anything is looked up, the typed string is read as a person who pasted it meant it: where it is read (the
starting release), what is cleaned from it, how it is matched against the identifiers of the graph, and what is
never read. The result says each of these (``read_at``, ``read_at_given``, ``match``, ``graph_id``,
``other_readings``), so an answer can always be traced back to the string. What happens after the string is read is
on :doc:`concepts`.


.. _reading-an-identifier:
.. _reading-starting-release:
.. _reading-two-questions:

Two questions, and the starting release
---------------------------------------

**Two questions, two ways of calling.** *What does this string denote?* is the default (no ``from_release``): the
string is read where it holds at the target release, else at the latest release at which it does, against every
release: its meanings (:py:meth:`idtrack.graph.TheGraph.meanings`: one per record of the database that issued it; an
accession, an NCBI gene id or an Ensembl id is its own record and has one) that do not hold where it is read and lead
to other genes are listed in ``result.other_readings`` (``reason="other_release"``, with their releases and the genes
they lead to; the meanings that lead to one set of genes, as the records of two databases that named one gene, are
one reading over their releases), and a note gives each with the years its releases span. A meaning of the answer's
own genes is no other meaning. What is listed beside an answer never changes it: a meaning whose search to the target
release needs more than the search's budget (:ref:`limitation-budget`) is listed with its releases, without genes
(``reason="not_followed"``, the note ``other_reading_not_followed``), and the answer stands. A name reused for another
gene is so read in its present meaning, its earlier meaning listed beside the answer (:ref:`limitations`).
:py:func:`idtrack.dating.read_by_meanings` is the one
function every entry point calls for it (:py:meth:`idtrack.API.convert`, :py:meth:`idtrack.API.convert_many`,
``idtrack convert``).

*What became of what release R called so?* is a release, a range or ``"infer"`` you give (``from_release=96``,
``from_release=ReleaseRange(74, 75)``; ``"infer"`` dates a batch from its own identifiers and reads it at that
range, :doc:`dating`): the identifiers are read as that release wrote them and followed as its gene models (at every
release of a range at which the graph holds the string; a tie where the answers differ inside the range, with the
note ``answers_differ_in_range``). Give a release for a table whose features are one release's gene models (a count
matrix made with one annotation): its ids then name those models, also where Ensembl later moved an id's transcripts
to another gene. This is the question the tools that take a dataset's features ask by default (the harmonizer, the
join's lists and the vocabulary map: :doc:`harmonization`, :doc:`joining`, :doc:`vocabularies`), because a matrix's
features are a release's models. It is never chosen for you by the default call.

Where it is read: with ``from_release``, the identifier is read at that release. Without it, it is read at the target
release if it exists there, and otherwise at the latest release at which it exists; the result says which release was
used (``read_at``, a :py:class:`idtrack.releases.ReleaseRange` of one release) and what you gave (``read_at_given``,
``None`` without ``from_release``). The rule is the same for Ensembl ids, symbols and the ids of other databases. A
symbol given without ``from_release`` is therefore read as what it names at the target release (or at its latest
release), not as what it named years ago.

One release decides both what a string means and where it is read: ``RNR1`` with ``to_release=90`` is read at 90, where
it is NCBI's symbol of MT-RNR1 (and a synonym of NR4A2), exactly as with ``from_release=90``. What a string meant at
other releases only is not its answer, but the result reports it: ``result.other_readings`` lists such a reading with
``reason="other_release"``, the gene it led to and the releases at which the string had that meaning (``RNR1`` without a
release is NR4A2's synonym, and MT-RNR1's symbol of releases 86 to 93 and 95 is reported); give ``from_release`` to read
it there.

If the graph does not hold the identifier at a given ``from_release`` (a wrong release, an id of a database the graph
does not include at that release, a name of an early release whose source the graph lacks),
:py:meth:`idtrack.API.convert` reads it by the rule without ``from_release`` and says so: ``read_at_fallback`` is
true, ``read_at_given`` is the release you gave, and the result has the note ``read_at_another_release``, a warning (the
first note of a result with targets, whose status stays ``"converted"`` or ``"tie"``; after the note of its status in a
result without targets).

``read_at`` is the release the string was read at, also in a result without targets. Such an answer is what the
identifier meant where it was read, which can be another gene than the one it meant at the release you gave: the note
says so in every output, a batch's ``summary()`` counts it among the notes, and the harmonizer says so in
``idtrack_reason``. (The engine, :py:meth:`idtrack.engine.Track.convert`, raises
:py:class:`idtrack.errors.InactiveAtReleaseError` instead, naming the releases at which the identifier exists.)


.. _reading-cleaning:

What is cleaned
---------------

What a person who pasted a string did not mean is removed or refused before the string is matched, and the match
says so (:py:func:`idtrack.reading.read_identifier`; the prefixes are :py:data:`idtrack.results.MATCH_PREFIXES`):

* surrounding white space is ignored;
* invisible and control characters are removed (a byte-order mark at the start of a file, zero-width spaces and
  joiners, bidirectional marks, soft hyphens, control characters), compatibility forms are read as their plain
  characters (NFKC: full-width ``ＴＰ５３`` is ``TP53``) and Unicode's dashes (its category of dash punctuation and
  the minus sign) as ``-`` (``HLA–A`` is ``HLA-A``); the match is then prefixed ``unicode:``;
* quotation marks around the identifier (Unicode's initial and final quotes, the ASCII apostrophe, quotation mark and
  backquote), brackets that enclose it whole (``(CCDC198)``, ``<ENST00000269305>``, ``[TP53]``: the one at the
  start closes at the end), and the punctuation that ends a sentence, a clause or an item of a list at its end (Unicode's
  Terminal_Punctuation: ``;``, ``,``, ``.``, ``:``, ``!``, ``?``) are removed (``'Agt'``, ``ADORA3;`` and ``CCDC39.``
  are ``Agt``, ``ADORA3`` and ``CCDC39``); the match is prefixed ``punctuation:``. A quotation mark at one end only
  stays (``HSP70B'`` is a name), as do other punctuation (``IGH@``) and brackets that do not enclose the whole string
  (``(A)(B)``). A string in quotation marks is answered as the string within, whatever the mark: a quoted short word
  that is a gene's synonym only when letter case is ignored (``id`` in backquotes, for the synonym ``ID``) is
  answered with that gene, and its notes say each step (``match_punctuation``, ``match_synonym``, ``match_case``).
  A graph holds every value of Ensembl's cross references (identifiers, names, synonyms) read in the same way (with
  the Unicode reading above), so one that Ensembl writes in quotation marks or in brackets (a synonym ``(NOL1)``) is
  held without them, and a query with them and a query without them both find it;
* GENCODE's ``<id>_PAR_Y`` (the Y copy of a gene or transcript of a pseudoautosomal region) is read as the id; the
  match is prefixed ``par_y:`` and the Y copy, where Ensembl gives it an id of its own (release 110 on), is listed in
  ``alternative_locus_genes``;
* a spelling of a missing value (the strings pandas reads as missing by default, such as ``nan``, ``NA``, ``N/A``,
  ``None``, ``null``, ``<NA>`` and ``#N/A``, and pandas' ``NaT`` and UniProt's placeholder ``unknown``, in any letter
  case: :py:data:`idtrack.reading.MISSING_VALUES`) is refused with
  :py:class:`idtrack.errors.MissingValueError`, unless ``from_database`` names the database whose identifier it is
  (``NA`` is a synonym of a few genes, ``NaN`` an old one of SCN11A): pandas writes ``nan`` for a missing cell of a
  column converted to text, and a missing value is never a gene. A spelling as written (after white space and the
  Unicode reading) is never changed by a rule of form: named with a database, it is looked up exactly as written, so
  ``<NA>``, pandas' own text of a missing value, is not read as ``NA`` and is found by nothing. In a batch
  (:py:meth:`idtrack.API.convert_many`,
  :py:meth:`idtrack.API.date_list`) a cell that holds no value as Python, NumPy and pandas hold it (``None``,
  a float NaN, ``pd.NA``, ``NaT``: what ``df[column]`` gives for an empty cell before a cast to text) is that item's
  missing value too, and the rest of the batch is answered; any other value that is not a string refuses the batch;
* the graph's bookkeeping is no identifier: a string that begins with ``synonym_id::`` or is an Ensembl id with the
  version ``Void`` or ``Retired`` is refused with :py:class:`idtrack.errors.InvalidArgumentError`;
* a string longer than any identifier (:py:data:`idtrack.reading.MAX_IDENTIFIER_LENGTH`, 1,000 characters) and an
  Ensembl version of more digits than Ensembl stores (:py:data:`idtrack.reading.MAX_VERSION_DIGITS`, 5) are refused
  with :py:class:`idtrack.errors.InvalidArgumentError`.


.. _reading-not-read:

What is never read
------------------

Forms that are not read stay not found (never another gene): database prefixes (``HGNC:11998``, ``UniProtKB:P04637``,
``GeneID:7157``), NCBI gene ids written as numbers of a
spreadsheet (``7157.0``, ``7.157e+03``) or with leading zeros (``07157``), letters of other scripts that look like
Latin ones (a Cyrillic ``ТР53``), brackets, emoji and spaces inside an identifier (``TP(53)``, ``TP 53``), the text of
a terminal's escape sequence that is left once its control character is removed (``[1mTP53[0m``), and version forms
other than ``.<version>`` (``ENSG00000141510-5``, ``ENSG00000141510_5``, ``ENSG00000141510.v5``: a ``-`` or ``_`` and
digits after an Ensembl id is as often a tool's suffix for a repeated name as a version, so it is no version; so are
GENCODE's ids lifted to another assembly, ``ENSG00000223972.5_2``). A Greek
letter (``IL-1β``) and a date a spreadsheet made of a symbol (``1-Mar``) are not read as the answer either; their
readings are offered beside it (:ref:`reading-offered`).

**Names that software changed**, and what IDTrack does with each:

* a date a spreadsheet made of a symbol (``1-Mar``): not found, the symbols of that form offered beside it
  (:ref:`reading-offered`);
* the number a spreadsheet stores for such a date (``43525``): read as a number in every database whose ids are
  numbers, never as a date (:ref:`limitation-numbers`);
* an NCBI gene id a spreadsheet wrote as a number (``7157.0``, ``7.157e+03``) or with leading zeros (``07157``): not
  found;
* R's ``make.names``, which data frames apply to their column names: its ``.`` for ``-`` is read back by the separator
  step (``HLA.A`` is ``HLA-A``, :ref:`reading-matching`), and the ``X`` it puts before a name that begins with a digit
  is not (``X7SK`` is not found; remove the ``X``);
* a suffix that makes repeated names unique (``.1`` of R's ``make.unique``, ``-1`` of scanpy's
  ``var_names_make_unique``): in a batch, the copy of the item it repeats (:ref:`reading-rules`); alone, not found
  where the name with its suffix is no name of the graph (``TP53.1``).

An external node of the graph that carries no link (the key of a record that only the tables of the graph's evidence
name) is no identifier to a reading of a string: not by its exact name, not in another letter case or with separators folded, not
as a candidate of a string, and not in the dating of a list. A string that is also an identifier of a link (the same
string written by a database the graph holds as links) is read as that identifier.
The graph holds a symbol committee's own ids and UniProt's isoforms as records of the genes
(:ref:`selected-databases`): each is such a node, so ``HGNC:11998`` is not found, as above; an isoform accession is
read by the rules of its form (:ref:`reading-forms`).


.. _reading-matching:

Matching the string
-------------------

**Where.** An identifier exists at a release when a database has it there on the genome assembly that Ensembl
maintained at that release: human GRCh37 is still listed beside GRCh38 with its names of release 75, and a name that
only GRCh37 lists today does not exist today. When a string can mean several nodes of the graph (a symbol that was the
name of one gene and is a synonym of another today), the one that exists at the release asked about (``from_release``;
without it the target release) is taken; where none exists there, the string is read at the latest release at which
one of them does. An Ensembl stable id is never passed over for a synonym spelt the same.

**The steps**, in this order; each is tried on names, then on synonyms, before the next:

1. exactly (``exact``);
2. ignoring letter case (``case``: ``enst00000016171`` is ``ENST00000016171``, since Ensembl's own ids are written in
   capitals only);
3. taking ``-``, ``_`` and ``.`` as one character (``separator``: ``HLA_A`` is ``HLA-A``);
4. for a versioned accession, with the version written (``version``: :ref:`reading-accession-versions`).

Nothing else is ever cut off an external id (``SLA.7`` is not ``SLA``).

**"Exactly" means as a database wrote the identifier at the release it is read at.** Databases change the letter case
of a name over the releases, two databases can write one name in two ways (at release 75 MGI wrote the mouse gene
``Bap1`` and UniProt wrote it ``BAP1``), and one database can give two genes one name in two cases (``Tc`` is a
synonym of one mouse gene, ``tc`` one of Noto). Each of these spellings is an exact match where it was written, and is
not taken for another gene's synonym spelt the same: ``BAP1`` with ``from_release=75`` is that gene exactly. (Today no
database writes the name so, and ``BAP1`` is exactly a synonym of another mouse gene; but a string in one letter case
is first read as a mouse symbol without letter case, :ref:`reading-rules`, and answers ``Bap1``.)

**One node, every spelling.** The graph keeps one node per identifier, named as at its last release (what
``result.graph_id`` shows), and keeps the spelling of every link of it (identifier, Ensembl id, database, release). A
string matched exactly is followed only through the links spelt as it is typed (``Tc`` reaches the first gene's
synonym alone, ``tc`` Noto's); a string matched only by letter case is followed through all of them (``TC`` reaches
both).


.. _reading-rules:

Four rules between readings
---------------------------

Four rules decide between readings of one string, and the result reports every other reading it set aside or joined
(``result.other_readings``, :py:class:`idtrack.results.OtherReading`: the node, its match, why, and the genes it
would answer):

* **Symbols without letter case first, where symbols are written in mixed case.** MGI writes mouse symbols with a
  capital and then small letters (``Trp53``); the graph says so (:py:meth:`idtrack.graph.TheGraph.symbol_case`: most
  of the organism's symbols have a small letter). There, a string in one letter case (``AR``, ``CCK``, ``nos2``) that
  is not exactly a name of the release is read first as a symbol without letter case where that names exactly one
  gene: ``AR`` is ``Ar``, not the three genes whose synonym ``AR`` is (the exact synonym is reported among ``other_readings``,
  ``reason="symbol_without_case"``). With ``from_database`` naming another database the rule is off.
* **Names made unique by single-cell tools.** Tools append ``-1``, ``.1`` or ``_1`` to repeated feature names. In a
  batch (:py:meth:`idtrack.API.convert_many`, and so in the harmonizer), an item that is another item of the batch
  with such a suffix, and is itself no exact name where it is read alone (at ``from_release`` where the graph holds
  it there, else where :py:meth:`idtrack.API.convert` reads it) nor a name at any other release (``RNU6-16``, HGNC's
  symbol at releases 68 to 72, beside ``RNU6``), is that item's copy: its result is the item's, its
  match prefixed ``copy:`` (``SRF.1`` beside ``SRF``; ``IGHV3-30-2`` beside ``IGHV3-30`` stays a name of its own, and
  so does pig ``SLA-10``, a name of release 68, beside ``SLA``; a string the graph reads, as a synonym too, is no
  copy of an item the graph does not read at all: ``NKX2.2``, a synonym of NKX2-2, beside ``NKX2``, which names nothing,
  is answered as alone, since a tool repeats the names of an annotation, which the graph reads). Every other item of a batch is answered as a single
  conversion answers it. An Ensembl id with such a suffix (``ENSG00000141510-1`` beside ``ENSG00000141510``) is
  neither a copy nor a version: it stays not found, never another gene. A versioned accession written with a version
  (``NM_000546.5`` beside ``NM_000546``) is that version, read as it is alone, never a copy. In any call, such a string is not read, with its separators taken as one or without letter case, as a synonym of
  another gene than the one an authority's symbol written before the suffix names at the release asked about
  (:ref:`limitation-suffix`): ``SRF.1`` alone is not the synonym ``SRF-1`` of SPATA6 (the reading is reported,
  ``reason="make_unique_suffix"``, and ``SRF.1`` is not found). A name is still read so (``MIR138_2`` is
  ``MIR138-2``). An item is read by the other items of its batch only where it is a copy, and it is one also where
  alone it is a name by a looser reading: ``Y-RNA-2`` alone is read with its separators taken as one, as
  ``Y_RNA.2``, a name of an earlier release, and answers that name's gene; beside ``Y-RNA`` it is that item's copy
  (``copy:separator``) and answers its tie:

  .. literalinclude:: examples/reading/05_copy.py
      :language: python

  .. literalinclude:: examples/reading/05_copy.out
      :language: text

* **A separator reading of several names that exist at one release is one answer.** Where ``-``, ``_`` and ``.``
  read as one reach several names of the release read, their answers join, the second reading reported
  (``reason="same_step"``), and the best answer of every reading whose answer rests on the strongest kind of statement among them
  belongs to the answer (a reading answered by Ensembl's record before one answered only by a shared identifier); a
  tie where that holds more than one gene. Readings that never exist at one release are not joined:
  mouse ``AY172335-1`` is a name at releases 54 to 56 and ``AY172335.1`` at 57 to 60, so ``AY172335_1`` without a
  release is read at 60, as ``AY172335.1``, alone.
* **Two ids that share a number.** A string of digits is read in every database whose ids are numbers (NCBI gene,
  numeric Havana and RefSeq ids of early releases); genes that only other numbering schemes attach it to are not
  ranked below each other by how many databases attach it: they tie. Each candidate names the databases it was read
  through (``Candidate.entry_databases``). Written with a version, such a number is read by the database that has it
  with that version at the release read: human ``2633.1`` with ``from_release=51`` is the Havana translation number
  of releases 50 and 51 (ENSG00000116783). Where no database has it so at that release (``2633.1`` without a release),
  the version reading is taken where it exists, and the other reading, ``2633`` as an id of the database that writes
  no version (NCBI's gene id of GBP1), is reported beside it (``reason="unversioned_database"``).


.. _reading-offered:

Readings offered beside the answer
----------------------------------

Three rules add a reading of the string to ``result.other_readings``, each with a note that says it in words
(:doc:`notes`). None of them changes the answer: the status, the candidates and the best answer are those of the
string as read above. A reading beside the answer whose own search needs more than the search's budget is listed as
not followed (``reason="not_followed"``, without genes; the note ``other_reading_not_followed``).

* **A name that is also another gene's synonym.** A string that a step reads as a name is also looked up as a synonym
  by the same step at the same release; where a database records it there as a synonym of genes the name does not
  stand for, that synonym is reported (``reason="synonym_of_another_gene"``, note ``other_reading``). ``MCM2`` is HGNC's
  symbol of MCM2 and also HGNC's recorded synonym of MCM7; ``TAZ`` is UniProt's gene name of TAFAZZIN and HGNC's
  recorded synonym of WWTR1. The name is the answer.
* **A date a spreadsheet made of a symbol.** A spreadsheet reads a symbol of letters and digits whose letters begin a
  month's English name (three letters or more) and whose digits are a day of that month as a date, and writes it so:
  ``MARCH1`` becomes ``1-Mar``, ``SEPT2`` ``2-Sep``. A string written as such a date (a day of one or two digits and
  a month's name, joined by a hyphen, a slash or a space, a year after them or not: ``1-Mar``, ``01-Mar-2019``,
  ``Mar-1``) is read as each symbol of that form that the graph holds, by the rules above at the release read
  (:py:func:`idtrack.reading.spreadsheet_names`; ``reason="spreadsheet_date"``, note ``spreadsheet_date``); its own
  status stays ``not_found``. The number a spreadsheet stores for a date (``43525``) names no month and is not read
  so (:ref:`limitation-numbers`).
* **A Greek letter.** A string with a Greek letter is read with each Greek letter written as its Latin initial, the
  first letter of the last word of its name in Unicode with its accents taken off (``β``, GREEK SMALL LETTER BETA, is
  ``B``), and that form again without the separators ``-``, ``_``, ``.`` and spaces that prose writes before the letter
  and symbols do not (:py:func:`idtrack.reading.latin_forms`: ``IL-1β`` is read as ``IL-1B`` and as ``IL1B``, ``TNFα``
  as ``TNFA``); each form the graph holds is a reading (``reason="greek_letter"``, note ``greek_letter``).

.. literalinclude:: examples/reading/01_spreadsheet.py
    :language: python

.. literalinclude:: examples/reading/01_spreadsheet.out
    :language: text


.. _reading-match:

How the reading is reported, and naming the database
-----------------------------------------------------

``result.match`` says how the string matched: a step (``"exact"``, ``"case"``, ``"separator"``, ``"version"``,
``"version_newer_than_graph"``, ``"version_not_judged"``: :py:data:`idtrack.results.MATCH_STEPS`) after the prefixes
that apply (``"copy:"``, ``"unicode:"``, ``"punctuation:"``, ``"par_y:"``, ``"lrg:"``, ``"synonym:"``:
:py:data:`idtrack.results.MATCH_PREFIXES`), for example ``"punctuation:synonym:exact"``. ``result.graph_id`` is the
identifier it was read as (a synonym written as it is; the match says it is a synonym), and ``result.from_databases``
the databases that attach the identifier to its genes at the release it was read at (to a gene itself or to one of its
transcripts or translations; a synonym's database by its own name).

With ``from_database="HGNC Symbol"`` the string is read as an id of that database (its names; where none of its names
matches at any release, the synonyms it records): it stands only for the genes that HGNC attaches it to, and between
those the evidence of every database still counts (a symbol that the named database gives to two genes, of which other
databases confirm one, is that one). The synonyms a database records are no target: ``to_database`` is a database's
ids.


.. _reading-copies:

Copies and records
------------------

Copies on alternative loci and patches are listed apart (``alternative_locus_genes``) beside a gene of the reference
sequence (:ref:`concept-places`). So is the Y copy of a pseudoautosomal gene (a gene of a pseudoautosomal region of Y)
beside the gene at its place on X, the region of Y read on the region of X it repeats (from release 110 Ensembl gives
the Y copies ids of their own: ``PLCXD1`` is the X gene, the Y copy listed apart; the regions are GRC's,
:py:data:`idtrack.organisms.PSEUDOAUTOSOMAL_REGIONS`; one rule of genes and places, :py:mod:`idtrack.graph.genes`).

An LRG record's id (``LRG_321``) answers the gene the record describes (TP53), the match prefixed ``lrg:`` and the
record listed apart in ``alternative_locus_genes``; so do its transcripts and translations (``LRG_321t1``,
``LRG_321p1``, and those of the GRCh37 releases, ``LRG_7_t1``). The record's gene id of the GRCh37 releases
(``LRG_7_g1``) also answers the gene the record describes, but its result lists that answer itself in
``alternative_locus_genes``, not the record (:ref:`limitation-lrg-gene-ids`):

.. literalinclude:: examples/reading/02_lrg.py
    :language: python

.. literalinclude:: examples/reading/02_lrg.out
    :language: text


.. _reading-forms:

Identifiers inside other forms
------------------------------

A string the graph does not hold can hold an identifier in a form that embeds it. Which forms do is measured by the
build from Ensembl's own rows, never typed: a prefix before another database's identifier (NCBI's labels
``LOC<NCBI gene id>``) and a suffix after it (UniProt's isoform accessions ``<Swiss-Prot accession>-<n>``, which
Ensembl attaches to the translations beside their entries); the graph's record lists them
(:py:attr:`idtrack.graph.GraphRecord.identifier_schemes`, ``embeds``). These are rules of the string alone, so a
string answers alike alone and in any batch:

* **An isoform accession** is read as written where Ensembl attaches the isoform at the release read (the genes that
  hold it there; without a release, at the target where it is attached there, else the latest release at which it
  is), with the match prefix ``isoform`` and the note ``match_isoform``, else as its entry, with the match prefix
  ``isoform_entry`` and the note ``match_isoform_entry``.
* **A label that embeds an identifier** and is no label of the graph itself (``LOC7157``) is read as the identifier
  it embeds, with the match prefix ``embedded``; a string the graph holds as a label is that label (``LOC`` labels
  that NCBI gives genes are read as written).
* **A header** (a FASTA header ``sp|P04637|P53_HUMAN``): the string is read at the characters that no identifier of
  the graph holds (measured over the graph's identifiers, ``|`` among them in every graph of the release), and each
  part that is an accession is read, with the match prefix ``embedded``: the first in the string, the others beside
  it in ``other_readings``, a tie where they name other genes. An accession is written with letters and digits and is
  an Ensembl id or a record of a database whose identifiers are records (one whose rows hold a label beside the
  accession, as UniProt's and NCBI's, or whose accessions have a scheme the build measured, as RefSeq's), or an
  isoform of one. A name, a synonym or a bare number is an identifier only as the whole string: ``MAGED4+MAGED4B``,
  ``7,157``, ``USP2*`` and ``{0}{1}`` stay not found. A string that is both a record of such a database and a name
  that the organism's name authority (HGNC, MGI, VGNC, NCBI's official symbols) gives a gene is a name, unless it is
  written in the accession scheme of the database that keeps it as a record: Ensembl's rows of some releases list
  symbols such as ``DUX4L2`` in RefSeq's column of accessions. White space never separates parts.

The batch's rule for the names a single-cell tool made unique (``SRF-1`` beside ``SRF``, :ref:`reading-rules`) never
reads a string of such a form as a copy: ``P04637-2`` beside ``P04637`` is an isoform.

.. literalinclude:: examples/reading/03_forms.py
    :language: python

.. literalinclude:: examples/reading/03_forms.out
    :language: text


.. _reading-versions:

Versions of Ensembl ids
-----------------------

An Ensembl gene id without version stands for its version at the starting release. A version the graph
does not hold is not answered with another version's gene: the result has no candidate, ``status`` is
``"unknown_version"`` and ``known_versions`` lists the versions that exist. The one exception is a version higher than every version the
graph holds of an id that is still active at the snapshot release: it may come from a release newer than the graph, so it
is read as the latest version (``ENSG00000141510.25`` as ``ENSG00000141510.21``) and ``match`` is
``"version_newer_than_graph"``. Transcript and translation ids are read like gene ids (with or without version) and
converted to their gene.


.. _reading-accession-versions:

Versions of sequence accessions
-------------------------------

Ensembl's cross references give the version of the sequence they attach (``xref.version``: RefSeq, UniProt, CCDS, the
EMBL protein ids, Havana's ids; a symbol or an NCBI gene id has none), and the graph keeps it per link and release
(:py:meth:`idtrack.graph.TheGraph.accession_versions`): which databases carry versions is Ensembl's statement, not a
list of names. An accession's versions are not ids of their own, as an Ensembl id's versions are, but what its links
attached at each release, so its rule is said of those links.

An accession written with a version (``match="version"``) is the accession as the links that attached that version carry it, read where they did: without ``from_release`` at the target release if they attached it there, else at the latest release at which they did (pig ``XM_003129161.3``, attached at 67 to 77 to ENSSSCG00000009034 and ENSSSCG00000026015, is read at 77 and answers ENSSSCG00000026015, the one of the two that lives on; ``XM_003129161.4``, attached at 78 to 89 to ENSSSCG00000009034 only, which Ensembl retired at 90, has no conversion to 116); with a ``from_release`` at which no link attached it, by that same rule (``read_at_fallback``). A version above every version the links attached is read as the latest (``match="version_newer_than_graph"``) only where the accession is attached at the graph's last release: only then can it be newer than Ensembl's import (pig ``XM_005662123.4``, an accession attached with version 1 at 78 to 82 and never after, is ``unknown_version``).

Any version that no link attached (below the latest, in a gap, or above all versions of an accession Ensembl no longer
attaches) is not answered (``status="unknown_version"``, ``known_versions`` the versions there are). An accession
without a version is read as every identifier is.

A version dates an accession only where it is a property of the sequence record that holds over time. UniProt's number
in Ensembl's tables is UniProt's version of the entry (``Q9TSV4.120``), which changes with the entry's annotation in
nearly every release; a typed ``P04637.4`` means a version of the sequence, which Ensembl's records do not hold.

The graph tells the two kinds apart from its own versions (:py:meth:`idtrack.graph.TheGraph.edit_counter_databases`): of
the pairs of consecutive releases at which one link (an accession, one version of an Ensembl id, a database) holds, the
share in which the version differs; above one half (:py:data:`idtrack.settings.VERSION_EDIT_COUNTER_SHARE`) the
database's number counts the record's edits. For such a database a typed version is not judged: the accession is read
without it, and the result says so (``match="version_not_judged"``, the note ``version_not_judged`` among ``result.notes``),
never ``unknown_version``. The shares on the graphs of Ensembl 116 (per cent of the pairs; a database without a
versioned link in a graph is not listed):

.. literalinclude:: examples/reading/04_version_shares.py
    :language: python

.. literalinclude:: examples/reading/04_version_shares.out
    :language: text


.. _reading-arguments:

Arguments
---------

Every argument is checked before the search starts: the identifier must be a string that is read as this page
says, the releases integers of the graph (:py:meth:`idtrack.API.releases`), ``to_database`` one of
:py:meth:`idtrack.API.final_databases` for the target release (case is ignored), ``from_database`` one of
:py:meth:`idtrack.API.external_databases`. An invalid argument raises an :py:class:`idtrack.errors.InputError` that
names it (``error.argument``) and the valid values (``error.allowed``): :py:class:`idtrack.errors.ArgumentTypeError`
(also a ``TypeError``) for a value of the wrong type, :py:class:`idtrack.errors.MissingValueError` for an empty
identifier or a missing value, :py:class:`idtrack.errors.InvalidArgumentError` for an internal name or a string too
long to be an identifier, :py:class:`idtrack.errors.UnknownReleaseError` and :py:class:`idtrack.errors.UnknownDatabaseError` (also
``ValueError``) for a value the graph does not have. Every error IDTrack raises is an
:py:class:`idtrack.errors.IdtrackError`; :py:mod:`idtrack.errors` describes the hierarchy.


.. _reading-a-list:

Reading a list
--------------

A list comes as a file: a 10x feature file, a matrix folder, an AnnData file, a table, a GEO series matrix, a GMT file
of gene sets. :py:func:`idtrack.read_gene_list` reads each by its form, without a graph, and says which column holds
Ensembl ids and which names; :py:meth:`idtrack.API.date_list` dates the list from its identifiers. Both are on
:doc:`dating`.

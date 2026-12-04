"""The rules of an identifier's form: a string read by the form of the string alone, the same alone and in any batch.

A world (:py:class:`tests.unit.test_graph_truth.World`, pig, releases 110 to 115 on assembly 111) is built by the real
builder, so that the forms in which one database's identifiers embed another's are measured by the build
(:py:attr:`idtrack.graph.TheGraph.identifier_schemes`), never typed. Each test names the plausible wrong version it
fails under.
"""

from __future__ import annotations

import collections
import os
import random
import types

import pytest

from idtrack import API, ids
from idtrack.build.builder import GraphMaker
from idtrack.graph.names import Readings
from tests.unit.test_graph_truth import World, lifetimes

RELEASES = range(110, 116)


def world() -> World:
    """Genes G1 to G5 at 110 to 115 (version 1), each with its translation ENSSSCP<n>.1, and their external ids.

    - Swiss-Prot accessions ``P1``, ``P2`` on the translations of G1, G2, and ``P3`` on those of G3 and G4, at every
      release;
    - UniProt's isoform accessions (a record of the translation, never a link): ``P1-2`` on G1's translation at 113
      to 115 only, ``P2-1`` on G2's at every release, ``P3-2`` on G4's at every release (an isoform that another gene
      than its entry's gene holds);
    - NCBI gene id ``7157`` and NCBI's label ``LOC5`` on G5, the symbol ``SRF`` on G3 and ``SRF-1`` nowhere;
    - the RefSeq accession ``NM_5`` on G5, and the symbol ``SRF2`` of G4, which a row of RefSeq also lists on G4 as an
      accession (as Ensembl's rows of some releases list symbols in RefSeq's column).
    """
    genes = lifetimes({f"ENSSSCG{n}": [(110, 115, 1)] for n in range(1, 6)})
    externals: dict[int, list] = {}
    for r in RELEASES:
        rows = [
            ("ENSSSCP1.1", "P1", "Uniprot/SWISSPROT", 111, "translation"),
            ("ENSSSCP2.1", "P2", "Uniprot/SWISSPROT", 111, "translation"),
            ("ENSSSCP3.1", "P3", "Uniprot/SWISSPROT", 111, "translation"),
            ("ENSSSCP4.1", "P3", "Uniprot/SWISSPROT", 111, "translation"),
            ("ENSSSCP2.1", "P2-1", "Uniprot_isoform", 111, "translation"),
            ("ENSSSCP4.1", "P3-2", "Uniprot_isoform", 111, "translation"),
            ("ENSSSCG5.1", "7157", "EntrezGene", 111),
            ("ENSSSCG5.1", "LOC5", "NCBI gene (formerly Entrezgene)", 111),
            ("ENSSSCG3.1", "SRF", "VGNC Symbol", 111),
            ("ENSSSCG5.1", "NM_5", "RefSeq_mRNA", 111),
            ("ENSSSCG4.1", "SRF2", "VGNC Symbol", 111),
            ("ENSSSCG4.1", "SRF2", "RefSeq_mRNA", 111),
        ]
        if r >= 113:
            rows.append(("ENSSSCP1.1", "P1-2", "Uniprot_isoform", 111, "translation"))
        externals[r] = rows
    return World("sus_scrofa", {111: genes}, externals=externals)


#: The embedding forms of the world as a build of real tables measures them (``TheGraph.identifier_schemes``): the
#: world's isoform accessions are links of its own, so its build has nothing to measure them by; the measurement
#: itself is tested on the cut tables' graph below.
WORLD_SCHEMES = {
    "Uniprot_isoform": {
        "forms": {"P*": 3},
        "embeds": [
            {"form": "", "prefix": "", "suffix": "-#", "database": "Uniprot/SWISSPROT", "rows": 3, "share": 1.0}
        ],
        "spellings": [],
        "scheme": None,
    },
    "RefSeq_mRNA": {"forms": {"NM_#": 1, "SRF#": 1}, "embeds": [], "spellings": [], "scheme": "NM_#"},
    "NCBI gene (formerly Entrezgene)": {
        "forms": {"LOC#": 2},
        "embeds": [{"form": "LOC#", "prefix": "LOC", "suffix": "", "database": "EntrezGene", "rows": 2, "share": 1.0}],
        "spellings": [],
        "scheme": None,
    },
}


@pytest.fixture
def api(monkeypatch, tmp_path) -> API:
    """An API over the built graph of the world, with the world's embedding forms and Swiss-Prot's label rows."""
    os.makedirs(tmp_path, exist_ok=True)
    w = world()
    w.install(monkeypatch)
    graph = GraphMaker(w.manager(tmp_path, 111)).construct_graph()
    monkeypatch.setattr(type(graph), "identifier_schemes", property(lambda self: WORLD_SCHEMES))
    # as a build of real tables records it: Swiss-Prot's rows hold a label (an entry name) beside the accession
    monkeypatch.setattr(
        type(graph), "label_names", property(lambda self: {"Uniprot/SWISSPROT": "UniProtKB/Swiss-Prot"})
    )
    return API(graph)


def best(result) -> list[str]:
    """The genes of the best answer of an API result."""
    return sorted({c.gene for c in result.candidates if c.best})


def test_the_embedding_forms_are_measured_by_the_build(real_world):
    """On the cut tables' human graph the build measures ``LOC<NCBI gene id>``, and the rule reads it.

    ``LOC`` and an NCBI gene id of the graph that no label spells so is read as that id (match ``embedded:``). Fails if
    the forms are typed (a form the build did not measure would be read), or not read from the graph's record. (The cut
    tables hold no isoform accession of UniProt; the isoform's form is read alike from the full graphs' records.)
    """
    api = real_world("homo_sapiens").api
    graph = api.graph
    forms = {(database, prefix, inner) for database, prefix, _pattern, inner in api._embedding_forms}
    measured = {
        (database, str(embed["prefix"]), str(embed["database"]))
        for database, scheme in graph.identifier_schemes.items()
        for embed in scheme["embeds"]
        if not str(embed["suffix"]).startswith(".")
    }
    assert forms == measured and ("NCBI gene (formerly Entrezgene)", "LOC", "EntrezGene") in forms
    names = graph._frozen().names
    numbers = (
        n
        for n in names
        if n.isdigit()
        and f"LOC{n}" not in graph.nodes
        and any("EntrezGene" in connection.databases for _target, connection in graph.xref_edges(n))
    )
    number = next(n for n in numbers if api.convert(n).candidates)
    embedded = api.convert(f"LOC{number}")
    assert embedded.match == "embedded:" + api.convert(number).match and best(embedded) == best(api.convert(number))


def test_an_isoform_is_read_as_written_where_ensembl_attaches_it(api):
    """``P3-2`` is held by G4's translation: it answers G4, not its entry's genes G3 and G4; match ``exact``.

    Fails if an isoform is always read as its entry (the tie of G3 and G4), or never read (not found, as the released
    package did).
    """
    result = api.convert("P3-2")
    assert best(result) == ["ENSSSCG4.1"] and result.match == "exact" and result.graph_id == "P3-2"
    # at a release given where it is attached, as written too
    assert best(api.convert("P1-2", from_release=114)) == ["ENSSSCG1.1"]
    assert api.convert("P1-2", from_release=114).match == "exact"


def test_an_isoform_held_as_a_record_is_read_as_written_and_says_so(api, monkeypatch):
    """Where the graph holds isoform accessions as records (no node of its own is read), ``P3-2`` reads as G4.

    A real build selects UniProt's isoforms as records: the string is no identifier the graph reads, and the rule of
    isoforms reads the genes that hold the record at the release read. Fails if that answer says ``exact`` with no
    note (a user would not see that a rule of form gave it): the match is ``isoform:exact`` and the note
    ``match_isoform`` says why.
    """
    graph = api.graph
    real = api._read_where

    def read_where(text, *args):
        return (Readings(()), False) if text == "P3-2" else real(text, *args)

    holder = types.SimpleNamespace(gene="ENSSSCG4.1")
    monkeypatch.setattr(api, "_read_where", read_where)
    monkeypatch.setattr(graph, "key_releases", lambda key: set(RELEASES) if key.accession == "P3-2" else set())
    monkeypatch.setattr(graph, "holders_of_key", lambda key, release, own=False: (holder,))
    result = api.convert("P3-2")
    assert (best(result), result.match, result.graph_id) == (["ENSSSCG4.1"], "isoform:exact", "P3-2")
    (record,) = (n for n in result.notes if n.code == "match_isoform")
    assert record.tone == "fact" and record.text == (
        "P3-2 is an isoform accession that Ensembl attaches to translations at the release read; it was read as the "
        "genes that hold it there."
    )


def test_an_isoform_not_attached_at_the_release_read_is_read_as_its_entry(api):
    """``P1-2`` at 111 (attached from 113 only) and ``P2-7`` (never attached) are read as their entries.

    The match carries the prefix ``isoform_entry``. Fails if the isoform is read at another release than the one given
    (``P1-2`` at 111 as written at 115), or if a suffix of a string that is no accession is cut (``SRF-1``).
    """
    at_111 = api.convert("P1-2", from_release=111)
    assert (best(at_111), at_111.match, at_111.graph_id) == (["ENSSSCG1.1"], "isoform_entry:exact", "P1")
    never = api.convert("P2-7")
    assert (best(never), never.match, never.graph_id) == (["ENSSSCG2.1"], "isoform_entry:exact", "P2")
    assert api.convert("SRF-1").status == "not_found"  # SRF is no accession of the database the form embeds
    assert api.convert("P9-2").status == "not_found"  # P9 is no accession of the graph


def test_an_identifier_after_a_prefix_is_read(api):
    """``LOC7157`` is no label of the graph and ``7157`` an NCBI gene id: read as it, match ``embedded:exact``.

    Fails if a prefix is cut from a string that is a label itself (``LOC5``), or from one whose rest is no id of the
    database the form embeds (``LOC99``).
    """
    result = api.convert("LOC7157")
    assert (best(result), result.match, result.graph_id) == (["ENSSSCG5.1"], "embedded:exact", "7157")
    assert api.convert("LOC5").match == "exact"
    assert api.convert("LOC99").status == "not_found"


def test_an_identifier_inside_a_header_is_read(api):
    """``sp|P2|X_PIG`` holds ``P2`` between characters that no identifier of the graph holds: read as ``P2``.

    Fails if the header stays not found, if a part that is no accession is read (a number, a name), or if white space
    splits a string (``SRF 1`` is no list of two identifiers).
    """
    header = api.convert("sp|P2|X_PIG")
    assert (best(header), header.match, header.graph_id) == (["ENSSSCG2.1"], "embedded:exact", "P2")
    nested = api.convert("sp|P3-2|X_PIG")  # an isoform inside a header: read as written, as alone
    assert (best(nested), nested.graph_id) == (["ENSSSCG4.1"], "P3-2")
    both = api.convert("P1|P2")  # two accessions of two genes: a tie, both read
    assert best(both) == ["ENSSSCG1.1", "ENSSSCG2.1"] and both.tie
    assert [o.graph_id for o in both.other_readings] == ["P2"]
    # a part is read only where it is an accession: never a bare number, a name or a synonym
    for junk in ("P9|7157", "{0}{1}", "SRF|7157", "X|SRF"):
        assert api.convert(junk).status == "not_found", junk
    gene = api.convert("gene|ENSSSCG2|x")  # an Ensembl id is an accession of its own
    assert (best(gene), gene.graph_id, gene.match) == (["ENSSSCG2.1"], "ENSSSCG2", "embedded:exact")
    assert api.convert("SRF 1").status == "not_found"


def test_a_name_that_a_records_database_also_lists_as_an_accession_is_no_part(api):
    """``SRF2`` is G4's VGNC symbol and a key of RefSeq's rows, but not of RefSeq's accession scheme: a name, no part.

    ``NM_5`` beside it, of RefSeq's scheme, is read as a part. Fails if a part is taken for an accession because some
    database that names records lists it as a key while the organism's name authority gives it a gene as a name.
    """
    assert api._accession("NM_5") and not api._accession("SRF2") and api._accession("P2")
    assert api.convert("X|SRF2").status == "not_found"
    read = api.convert("SRF2|NM_5")
    assert (best(read), read.match, read.graph_id, read.other_readings) == (
        ["ENSSSCG5.1"],
        "embedded:exact",
        "NM_5",
        (),
    )
    assert best(api.convert("SRF2")) == ["ENSSSCG4.1"]  # as the whole string it is the symbol


@pytest.mark.parametrize(
    "junk",
    ["{0}{1}", "a\r\nSet-Cookie: x=1", "7,157", "SRF' OR '1'='1", '{"identifier": "SRF"}', "SRF*", "^SRF$", "SRF+P1X"],
)
def test_a_string_of_junk_stays_not_found(api, junk):
    """Strings of no identifier's form: a template, a header injection, a number with a comma, a query, JSON, patterns.

    Fails if a part of such a string that is a name or a number is read as an identifier (each answered a gene).
    """
    assert api.convert(junk).status == "not_found"


def test_brackets_around_a_whole_identifier_are_read_as_written(api):
    """``(SRF)``, ``[7157]``, a backquoted ``P1`` and ``<P1>`` are ``SRF``, ``7157`` and ``P1`` read as written.

    Fails if brackets around a whole identifier leave it not found, or the inside is read by another rule.
    """
    for typed, text in (("(SRF)", "SRF"), ("[7157]", "7157"), ("`P1`", "P1"), ("<P1>", "P1")):
        result = api.convert(typed)
        assert result.graph_id == api.convert(text).graph_id and result.match.startswith("punctuation:"), typed


def test_every_string_answers_alike_alone_and_in_any_batch(api):
    """Shuffled and cut batches: every item is answered as alone, but for the copy a single-cell tool made.

    ``P1-2`` beside ``P1`` is an isoform, never ``P1``'s copy; ``SRF-1`` beside ``SRF`` is SRF's copy. Fails if the
    batch's rule for copies reads an isoform accession as a copy (the released package answered ``copy:exact``).
    """
    items = ["P1", "P1-2", "P2", "P2-1", "P2-7", "P3-2", "sp|P2|X_PIG", "SRF", "SRF-1", "7157", "LOC7157", "P1|P2"]
    rng = random.Random(20261202)  # noqa: S311 - a seeded order of the items, not a secret
    for kwargs in ({}, {"from_release": 111}, {"to_release": 113}):
        alone = {item: api.convert(item, **kwargs) for item in items}
        for _ in range(6):
            batch = rng.sample(items, rng.randint(2, len(items)))
            for item, result in zip(batch, api.convert_many(batch, **kwargs), strict=True):
                if item == "SRF-1" and "SRF" in batch:
                    assert result.match == "copy:exact" and best(result) == ["ENSSSCG3.1"]
                    continue
                assert result == alone[item], (item, batch, kwargs)


def test_a_reading_by_form_says_so_in_a_note(api):
    """An isoform read as its entry is a warning (``match_isoform_entry``); an identifier inside a label a fact.

    Fails if the reading by form is silent (a match prefix with no note), or if the two notes have other tones.
    """
    entry = api.convert("P2-7")
    (isoform,) = (n for n in entry.notes if n.code == "match_isoform_entry")
    assert isoform.tone == "warning" and isoform.text == (
        "P2-7 is an isoform accession that no translation holds at the release read; it was read as its entry P2."
    )
    (embedded,) = (n for n in api.convert("LOC7157").notes if n.code == "match_embedded")
    assert embedded.tone == "fact" and embedded.text == "LOC7157 holds 7157, which it was read as."
    assert "match_isoform_entry" not in api.convert("P3-2").note_codes()  # read as written: no note of a form


def test_a_synonym_written_in_brackets_is_held_without_them(monkeypatch, tmp_path):
    """The build reads every name and synonym as a query is read: brackets that enclose one whole are not held.

    A synonym of the cut pig tables that no other row writes, and that leads to one cross reference at the snapshot, is
    written in brackets at every release where Ensembl writes it. The graph holds it without the brackets, and the
    query with them and the query without them both find the gene it is a synonym of. Fails if the build keeps a value
    as written while a query is read without its brackets (the graph would hold ``(<synonym>)``, and neither query
    would find it).
    """
    from tests import _real_tables

    tables = _real_tables.RealTables.load("sus_scrofa")

    def column(entry, name):
        return dict(zip((c for c, _ in entry["columns"]), entry["data"])).get(name, [])

    written = {
        str(value)
        for (_, _, name), entry in tables.tables.items()
        if name == "xref"
        for key in ("dbprimary_acc", "display_label")
        for value in column(entry, key)
    }
    holders: dict[str, set[int]] = collections.defaultdict(set)
    for (_, release, name), entry in tables.tables.items():
        if name == "external_synonym" and release == tables.snapshot:
            for xref_id, synonym in zip(column(entry, "xref_id"), column(entry, "synonym")):
                holders[str(synonym)].add(int(xref_id))
    synonym = min(
        s for s, xrefs in holders.items() if len(xrefs) == 1 and s not in written and s.isalnum() and s[0].isalpha()
    )
    for (_, _, name), entry in tables.tables.items():
        if name == "external_synonym":
            names = [c for c, _ in entry["columns"]]
            values = entry["data"][names.index("synonym")]
            entry["data"][names.index("synonym")] = [f"({v})" if str(v) == synonym else v for v in values]
    monkeypatch.setattr(_real_tables.RealTables, "load", classmethod(lambda cls, organism, path=None: tables))
    world = _real_tables.RealWorld("sus_scrofa", tmp_path)
    graph = world.api.graph
    assert f"{ids.SYNONYM_PREFIX}{synonym}" in graph and f"{ids.SYNONYM_PREFIX}({synonym})" not in graph
    plain, bracketed = world.api.convert(synonym), world.api.convert(f"({synonym})")
    genes = sorted({c.gene for c in plain.best})
    assert genes and sorted({c.gene for c in bracketed.best}) == genes
    assert all(synonym in [m.name for m in graph.names_of(gene) if m.synonym] for gene in genes)
    assert "synonym" in str(plain.match) and str(bracketed.match).startswith("punctuation:")

"""The default reading: what a string denotes, by its meanings, each read once where it was last stated.

A world (:py:class:`tests.unit.test_graph_truth.World`, pig, releases 110 to 115 on assembly 111) is built by the real
builder. A name that two genes at two places carried one after the other has two meanings; a name that two genes at one
place carried has one. Each test names the plausible wrong version it fails under.
"""

from __future__ import annotations

import os

import pytest

from idtrack import API
from idtrack.build.builder import GraphMaker
from tests.unit.test_graph_truth import World, lifetimes

RELEASES = range(110, 116)
#: A database whose rows the graph's stored meanings do not hold: the names Ensembl displays (clone-based names).
DISPLAYED = "Clone_based_ensembl_gene"


def world() -> World:
    """Genes G1 to G6 at 110 to 115 (version 1), G3 and G4 at one place, the others each at its own.

    - ``RN``: G1's name at 110 to 112, G2's at 113 to 115 (two genes at two places: two meanings);
    - ``MOVED``: the same, but G1's in one database of displayed names and G2's in another;
    - ``ONE``: G3's name at 110 to 112, G4's at 113 to 115 (two genes at one place: one meaning);
    - ``STAY``: G5's name at every release; ``LATE``: G6's name at 114 and 115 only;
    - ``ALIAS``: a synonym of G1 at every release, never a name or an id of any database;
    - ``SAME``: G5's name in one database at 110 to 112 and in another from 113 (two meanings of one gene);
    - ``TWICE``: G1's name in two databases (110 and 111; 110 to 112), G2's from 113 (two meanings of G1, one of G2).
    """
    genes = lifetimes({f"ENSSSCG{n}": [(110, 115, 1)] for n in range(1, 7)})
    externals: dict[int, list] = {}
    for r in RELEASES:
        rows = [("ENSSSCG5.1", "STAY", DISPLAYED, 111)]
        rows.append(("ENSSSCG1.1" if r <= 112 else "ENSSSCG2.1", "RN", DISPLAYED, 111))
        # MOVED: G1's name in one database at 110 to 112, G2's in another from 113 (two meanings, two databases)
        rows.append(
            ("ENSSSCG1.1", "MOVED", "Clone_based_vega_gene", 111)
            if r <= 112
            else ("ENSSSCG2.1", "MOVED", DISPLAYED, 111)
        )
        rows.append(("ENSSSCG3.1" if r <= 112 else "ENSSSCG4.1", "ONE", DISPLAYED, 111))
        if r >= 114:
            rows.append(("ENSSSCG6.1", "LATE", DISPLAYED, 111))
        rows.append(("ENSSSCG1.1", "synonym_id::ALIAS", "synonym_id::VGNC Symbol", 111))  # only ever a synonym
        rows.append(("ENSSSCG5.1", "SAME", "Clone_based_vega_gene" if r <= 112 else DISPLAYED, 111))
        if r <= 111:
            rows.append(("ENSSSCG1.1", "TWICE", "Clone_based_vega_gene", 111))
        rows.append(("ENSSSCG1.1" if r <= 112 else "ENSSSCG2.1", "TWICE", DISPLAYED, 111))
        externals[r] = rows
    places = {"ENSSSCG3": (50_000, 50_500), "ENSSSCG4": (50_000, 50_500)}
    return World("sus_scrofa", {111: genes}, externals=externals, places=places)


@pytest.fixture
def api(monkeypatch, tmp_path) -> API:
    """An API over the built graph of the world."""
    os.makedirs(tmp_path, exist_ok=True)
    w = world()
    w.install(monkeypatch)
    return API(GraphMaker(w.manager(tmp_path, 111)).construct_graph())


def best(result) -> list[str]:
    """The genes of the best answer of an API result."""
    return sorted({c.gene for c in result.candidates if c.best})


def test_the_meanings_of_a_displayed_name_are_computed_by_the_stored_rule(api):
    """``RN`` has two meanings (G1, then G2: two places), ``ONE`` one (G3 and G4 at one place).

    Fails if the meanings of a name in a database outside the stored table are not computed (none), or if genes at one
    place are not joined.
    """
    graph = api.graph
    assert [(m.gene, sorted(m.releases)) for m in graph.meanings("RN")] == [
        ("ENSSSCG1", [110, 111, 112]),
        ("ENSSSCG2", [113, 114, 115]),
    ]
    assert [m.gene for m in graph.meanings("ONE")] == ["ENSSSCG3"]


def test_without_a_date_a_name_is_read_where_it_is_now_and_its_other_meaning_is_listed(api):
    """``RN`` answers G2 (its meaning at the target) and lists G1 with releases 110 to 112.

    Fails if the other meaning is not listed (the released package's other readings were empty for reused names).
    """
    result = api.convert("RN")
    assert best(result) == ["ENSSSCG2.1"]
    listed = [(o.reason, o.genes, o.releases) for o in result.other_readings]
    assert ("other_release", ("ENSSSCG1.1",), (110, 111, 112)) in listed


def test_a_release_given_is_the_other_question(api):
    """``from_release=111`` reads ``ONE`` as release 111 wrote it (G3), as the engine does; the default reads G4.

    ``"infer"`` asks the same question at the range a list dates itself to. Fails if a release the caller gives is read
    by meanings (``ONE`` would answer G4), or if the default call takes a date.
    """
    assert best(api.convert("ONE", from_release=111)) == ["ENSSSCG3.1"]
    assert best(api.convert("ONE")) == ["ENSSSCG4.1"]
    assert api.convert("ONE").read_at_given is None


def test_a_batch_reads_every_string_as_alone(api):
    """``convert_many`` without a release answers each string as ``convert`` does: the batch takes no date.

    Fails if the default call of a batch depends on the other items of the batch.
    """
    items = ["RN", "ONE", "STAY", "LATE", "MOVED"]
    batch = api.convert_many(items)
    for item, result in zip(items, batch, strict=True):
        assert result == api.convert(item), item
    assert batch.provenance.options["from_release"] is None and "dating" not in batch.provenance.options


def test_a_string_no_database_issued_is_never_answered_silently(api):
    """``ALIAS``, only ever a synonym, answers G1 with the match prefix ``synonym`` and the warning ``match_synonym``.

    Fails if an alias is answered as if a database had issued it as an identifier (no prefix, no warning).
    """
    result = api.convert("ALIAS")
    assert best(result) == ["ENSSSCG1.1"] and result.match == "synonym:exact"
    assert "match_synonym" in result.note_codes()


def test_meanings_of_one_string_in_two_databases_are_listed(api):
    """``MOVED`` named G1 in one database and then G2 in another: G2 today, and G1's meaning listed with its releases.

    Fails if a meaning in another database than the one of the answer is not listed.
    """
    result = api.convert("MOVED")
    assert best(result) == ["ENSSSCG2.1"]
    assert ("ENSSSCG1.1",) in [o.genes for o in result.other_readings]


def test_the_note_of_another_meaning_gives_its_releases_and_years(api):
    """``RN``'s meaning of 110 to 112 is noted with its releases and the years they span (2023 to 2024).

    Fails if a reused name's other meaning is noted without the years a reader dates a list by.
    """
    notes = [n for n in api.convert("RN").notes if n.code == "other_release" and "ENSSSCG1.1" in n.genes]
    assert notes and notes[0].text.startswith("At releases 110–112 (2023 to 2024), RN is read as RN")


def test_a_meaning_of_the_answer_s_own_gene_is_no_other_meaning(api):
    """``SAME`` names G5 in two databases one after the other: two meanings by record, one gene, none listed.

    Fails if a meaning that leads to the answer's own gene is listed as another reading (a note that says nothing).
    """
    assert len(api.graph.meanings("SAME")) == 2
    result = api.convert("SAME")
    assert best(result) == ["ENSSSCG5.1"]
    assert not [o for o in result.other_readings if o.reason == "other_release"]


def test_the_meanings_that_lead_to_one_other_gene_are_one_reading(api):
    """``TWICE`` named G1 in two databases before G2: G2 answers, and G1 is listed once, over 110 to 112.

    Fails if the records of two databases that named one other gene are two readings beside the answer.
    """
    result = api.convert("TWICE")
    assert best(result) == ["ENSSSCG2.1"]
    listed = [(o.genes, o.releases) for o in result.other_readings if o.reason == "other_release"]
    assert listed == [(("ENSSSCG1.1",), (110, 111, 112))]

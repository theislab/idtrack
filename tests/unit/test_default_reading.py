"""The default reading: what a string denotes, by its meanings, each read once where it was last stated.

A world (:py:class:`tests.unit.test_graph_truth.World`, pig, releases 110 to 115 on assembly 111) is built by the real
builder. A name that two genes at two places carried one after the other has two meanings; a name that two genes at one
place carried has one. Each test names the plausible wrong version it fails under.
"""

from __future__ import annotations

import os

import pytest

from idtrack import API, errors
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


def followed_world() -> World:
    """``BUSY``: G1's name at 110 to 112 and G3's from 113; G1 ends at 112 and Ensembl's record carries it to G2.

    The meaning of today (G3, listed at the target) is answered where it is read; the earlier meaning (G1) is followed
    over an event of Ensembl's record to G2, which takes more states of the search than the answer does.
    """
    genes = lifetimes({"ENSSSCG1": [(110, 112, 1)], "ENSSSCG2": [(113, 115, 1)], "ENSSSCG3": [(110, 115, 1)]})
    externals = {r: [("ENSSSCG1.1" if r <= 112 else "ENSSSCG3.1", "BUSY", DISPLAYED, 111)] for r in RELEASES}
    return World(
        "sus_scrofa",
        {111: genes},
        events=[(7, "ENSSSCG1", 1, "ENSSSCG2", 1, 0.9)],
        sessions=[(7, 112, 113)],
        externals=externals,
    )


@pytest.fixture
def followed(monkeypatch, tmp_path) -> API:
    """An API over the built graph of :py:func:`followed_world`."""
    os.makedirs(tmp_path, exist_ok=True)
    w = followed_world()
    w.install(monkeypatch)
    return API(GraphMaker(w.manager(tmp_path, 111)).construct_graph())


def _states(api: API, monkeypatch, **arguments) -> list[int]:
    """The states that each search of one conversion counted, in the order the searches were made."""
    from idtrack.engine import track

    made: list = []
    kept = track._Search.__init__

    def init(self, *args, **kwargs):
        kept(self, *args, **kwargs)
        made.append(self)

    with monkeypatch.context() as patch:
        patch.setattr(track._Search, "__init__", init)
        api.convert("BUSY", **arguments)
    return [search.states for search in made]


def test_an_answer_found_is_never_discarded_by_the_search_of_another_meaning(followed, monkeypatch):
    """Where following another meaning needs more than the budget, the answer stands and the meaning is listed as not followed.

    ``BUSY`` answers G3 with the default budget and lists G1's meaning with the gene it leads to (G2). With a budget
    that the answer's search fits and the other meaning's search does not, the answer is the same and the meaning is
    listed with its releases and without genes (``not_followed``), with the note ``other_reading_not_followed``; a
    batch gives the same result. Fails where the budget's error of the other meaning's search becomes the conversion's
    (raised by ``convert``, the status ``error`` in a batch), as it did while the answer was thrown away.
    """
    whole = followed.convert("BUSY")
    assert best(whole) == ["ENSSSCG3.1"]
    assert [(o.reason, o.genes, o.releases) for o in whole.other_readings] == [
        ("other_release", ("ENSSSCG2.1",), (110, 111, 112))
    ]
    counted = _states(followed, monkeypatch)
    answer = max(_states(followed, monkeypatch, from_release=115))
    other = max(_states(followed, monkeypatch, from_release=112))
    assert max(counted) == other > answer  # the other meaning's search is the larger one
    result = followed.convert("BUSY", budget_states=answer)
    assert best(result) == best(whole) and result.status == whole.status and result.decided_by == whole.decided_by
    assert [(o.graph_id, o.reason, o.genes, o.releases) for o in result.other_readings] == [
        ("BUSY", "not_followed", (), (110, 111, 112))
    ]
    (note,) = (n for n in result.notes if n.code == "other_reading_not_followed")
    assert note.releases == (110, 111, 112) and "110–112" in note.text and "budget_states" in note.text
    assert "other_release" not in result.note_codes() and "other_reading_not_followed" not in whole.note_codes()
    (item,) = followed.convert_many(["BUSY"], budget_states=answer)
    assert item == result and item.error is None
    # asked at the release of the other meaning, the same search is the answer's, and its budget is the answer's
    with pytest.raises(errors.SearchBudgetExceededError) as stopped:
        followed.convert("BUSY", from_release=112, budget_states=answer)
    assert stopped.value.seconds is None and " s " not in str(stopped.value)
    (item,) = followed.convert_many(["BUSY"], from_release=112, budget_states=answer)
    assert item.status == "error" and item.error.type == "SearchBudgetExceededError"


def test_no_default_conversion_reads_the_clock(api, monkeypatch):
    """With the engine's clock jumping an hour at every reading, every result is what it is under the real clock.

    No budget of seconds is set by default, so the clock is never read and a result cannot depend on the machine.
    Fails where a default conversion reads the clock at all (a default budget of seconds made an asking that
    converts on one machine an error on another).
    """
    from idtrack.engine import track

    items = ["RN", "ONE", "STAY", "LATE", "MOVED", "ALIAS", "SAME", "TWICE", "ENSSSCG1", "ENSSSCG4.1", "NOTHING"]
    askings = [{}, {"from_release": 111}, {"to_release": 110}, {"inference": False}, {"explain": True}]
    real = [(api.convert_many(items, **asking), [api.convert(item, **asking) for item in items]) for asking in askings]
    readings = []

    class Clock:
        @staticmethod
        def monotonic() -> float:
            readings.append(1)
            return 3600.0 * len(readings)

    monkeypatch.setattr(track, "time", Clock)
    for asking, (batch, singles) in zip(askings, real, strict=True):
        assert list(api.convert_many(items, **asking)) == list(batch), asking
        assert [api.convert(item, **asking) for item in items] == singles, asking
    assert api.search.budget_seconds is None and not readings
    api.convert("RN", budget_seconds=5.0)  # a caller who gives a budget of seconds has the clock read
    assert readings

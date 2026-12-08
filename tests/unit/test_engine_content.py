"""The statement of content (:py:mod:`idtrack.engine.content`) and the answer by content where the record is silent.

Graphs written by hand (releases 1 to 9; assembly 37 serves 1 to 4, 38 serves 5 to 9), with the part events stored as
a built graph stores them. Each test is named for the rule it proves and says the plausible wrong version it fails
under; the designs' worked cases (a transcript held first by a host, a gene nested in another, a gene whose
transcripts went to two genes) are among them, as shapes, never as named genes.
"""

from __future__ import annotations

from idtrack import API
from idtrack.engine import content
from idtrack.engine.decide import named
from idtrack.graph.store import _PartEvents
from tests.unit.test_explained_path import _Writer
from tests.unit.test_graph_evidence import ranks, translation


def _with_part_events(w: _Writer, events: list[tuple[str, str, int, float]]):
    """Freeze a hand-written graph and store its transcripts' events ``(old, new, old release, score)``."""
    graph = w.graph.freeze()
    store = graph._frozen()
    n = store.index
    names = sorted({name for old, new, _, _ in events for name in (old, new)})
    store.part_events = _PartEvents.of(
        [(n[old], n[new], release, release + 1, 0, score) for old, new, release, score in events], ranks(graph, names)
    )
    store.check_tables()
    return graph


def test_content_is_read_at_the_target_not_at_the_first_holder():
    """A transcript that sat under a host for some releases and then under a gene of its own arrives at that gene.

    ``A.1`` (1 to 4) is retired without a successor; its transcript ``T1.1`` is ``H.1``'s at 5 and 6 and ``B.1``'s from
    7. Fails under a step-wise reading that takes the first holder (``H.1``), and under the link through the shared
    transcript, which enters ``H.1`` at the nearer release.
    """
    w = _Writer()
    w.gene("A", [(1, 1, 4)]).gene("H", [(1, 1, 9)]).gene("B", [(1, 7, 9)])
    w.transcript("T1.1", "A.1", range(1, 5)).transcript("T1.1", "H.1", range(5, 7))
    w.transcript("T1.1", "B.1", range(7, 10))
    graph = w.graph.freeze()
    said = content.content(graph, "A.1", 3, 9)
    assert named(said.rows, None)["content"] == ("B.1",)
    assert said.votes == {"B.1": 1}
    result = API(graph).convert("A.1", from_release=3, explain=True)
    assert result.genes == ("B.1",)
    assert result.decided_by == "content"
    (step,) = (result.path.steps[i] for i in result.best[0].path)
    assert (step.kind, step.source, step.target, step.reason) == ("kept_transcript", "A.1", "B.1", "kept_transcript")
    assert result.record_answer == ()
    assert result.best[0].content == (1, 1)


def test_one_transcript_one_vote_and_the_counts_are_shown():
    """The gene that holds most of the transcripts is named, with its share "2 of 3"; the other is a candidate row.

    Fails under a share by translations or by records (counted twice), or where any holder at all is named.
    """
    w = _Writer()
    w.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    for name in ("T1.1", "T2.1", "T3.1"):
        w.transcript(name, "A.1", range(1, 5))
    w.transcript("T1.1", "B.1", range(5, 10)).transcript("T2.1", "B.1", range(5, 10))
    w.transcript("T3.1", "C.1", range(5, 10))
    translation(w, "P1.1", "T1.1", range(1, 10))
    graph = w.graph.freeze()
    said = content.content(graph, "A.1", 2, 9)
    assert said.votes == {"B.1": 2, "C.1": 1}
    assert named(said.rows, None)["content"] == ("B.1",)
    assert [(row.kind, row.gene, row.objects, row.votes) for row in said.rows] == [
        ("kept_transcript", "B.1", ("T1", "T2"), True),
        ("kept_transcript", "C.1", ("T3",), True),
    ]
    result = API(graph).convert("A.1", from_release=2)
    assert result.genes == ("B.1",)
    assert result.best[0].content == (2, 3)


def test_an_even_share_is_a_tie():
    """Where two genes hold as many of the transcripts, the content names both: no threshold breaks it."""
    w = _Writer()
    w.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    w.transcript("T1.1", "A.1", range(1, 5)).transcript("T2.1", "A.1", range(1, 5))
    w.transcript("T1.1", "B.1", range(5, 10)).transcript("T2.1", "C.1", range(5, 10))
    result = API(w.graph.freeze()).convert("A.1", from_release=2)
    assert result.status == "tie"
    assert result.genes == ("B.1", "C.1")
    assert result.decided_by == "tie"


def test_a_transcript_is_carried_by_its_own_recorded_events():
    """A transcript whose id ends is carried by its own events to the id listed at the target, and votes there.

    ``T1.1`` of ``A.1`` (1 to 4) is followed at 4 by ``T5.1`` (0.9), ``B.1``'s from 5. Fails where only kept ids carry.
    """
    w = _Writer()
    w.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
    w.transcript("T1.1", "A.1", range(1, 5)).transcript("T5.1", "B.1", range(5, 10))
    graph = _with_part_events(w, [("T1.1", "T5.1", 4, 0.9)])
    said = content.content(graph, "A.1", 2, 9)
    assert named(said.rows, None)["content"] == ("B.1",)
    (row,) = said.rows
    assert (row.kind, row.objects, row.events) == ("transcript_history", ("T1",), (("T1.1", "T5.1", 4, 5, 0.9, None),))


def test_a_fork_in_a_parts_record_votes_for_none():
    """A part whose record leads to two ids gives every branch as a marked candidate and votes for none.

    ``T1.1`` forks at 4 into ``T5.1`` (``B.1``'s) and ``T6.1`` (``C.1``'s); ``T2.1`` is kept under ``C.1``. Fails where
    the fork's higher score votes (``B.1`` would tie with ``C.1``) or where both branches vote.
    """
    w = _Writer()
    w.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    w.transcript("T1.1", "A.1", range(1, 5)).transcript("T2.1", "A.1", range(1, 5))
    w.transcript("T5.1", "B.1", range(5, 10)).transcript("T6.1", "C.1", range(5, 10))
    w.transcript("T2.1", "C.1", range(5, 10))
    graph = _with_part_events(w, [("T1.1", "T5.1", 4, 0.9), ("T1.1", "T6.1", 4, 0.2)])
    said = content.content(graph, "A.1", 2, 9)
    assert said.votes == {"C.1": 1}
    assert named(said.rows, None)["content"] == ("C.1",)
    assert {(row.gene, row.kind, row.votes) for row in said.rows} == {
        ("B.1", "transcript_history", False),
        ("C.1", "transcript_history", False),
        ("C.1", "kept_transcript", True),
    }


def test_a_translation_stands_only_for_a_transcript_that_cannot_be_carried():
    """A transcript whose record reaches nothing is stood for by its translation, carried by its own id.

    ``T1.1`` (with translation ``P1.1``) ends at 4 without an event; ``P1.1`` is held from 5 through ``T9.1`` of
    ``B.1``. Fails where translations are counted beside their transcripts, or never.
    """
    w = _Writer()
    w.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
    w.transcript("T1.1", "A.1", range(1, 5)).transcript("T9.1", "B.1", range(5, 10))
    translation(w, "P1.1", "T1.1", range(1, 5))
    translation(w, "P1.1", "T9.1", range(5, 10))
    said = content.content(w.graph.freeze(), "A.1", 2, 9)
    assert named(said.rows, None)["content"] == ("B.1",)
    assert [(row.kind, row.objects) for row in said.rows] == [("kept_translation", ("P1",))]


def test_content_reads_both_directions():
    """Rule H: towards an earlier release the same rule carries the transcripts back and reads their holders there."""
    w = _Writer()
    w.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
    w.transcript("T1.1", "A.1", range(1, 5)).transcript("T1.1", "B.1", range(5, 10))
    w.transcript("T7.1", "A.1", range(1, 5)).transcript("T8.1", "B.1", range(5, 10))
    graph = _with_part_events(w, [("T7.1", "T8.1", 4, 0.7)])
    said = content.content(graph, "B.1", 8, 2)
    assert said.votes == {"A.1": 2}
    assert {row.kind for row in said.rows} == {"kept_transcript", "transcript_history"}


def test_content_does_not_answer_where_the_record_speaks():
    """Rule A: the content answers only where the record is silent; where the record names a gene, it stands here.

    ``A.1`` is replaced at 4 by ``B.1`` while its transcript went to ``C.1``. Fails where content speaks first.
    """
    w = _Writer()
    w.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    w.event("A.1", "B.1", 4, 0.9)
    w.transcript("T1.1", "A.1", range(1, 5)).transcript("T1.1", "C.1", range(5, 10))
    result = API(w.graph.freeze()).convert("A.1", from_release=2)
    assert result.genes == ("B.1",)
    assert result.record_answer == ("B.1",)


def test_content_answers_without_inference():
    """Rule K: ``inference=False`` asks the record and the content (Ensembl's record at two levels)."""
    w = _Writer()
    w.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
    w.transcript("T1.1", "A.1", range(1, 5)).transcript("T1.1", "B.1", range(5, 10))
    assert API(w.graph.freeze()).convert("A.1", from_release=2, inference=False).genes == ("B.1",)


def _forking(levels: int):
    """``A.1`` (1 to 2) holds ``T0``; from release 2 on each transcript id is followed by two new ids, for *levels* events.

    The ids of the last level are ``B.1``'s. One part, and two to the power of *levels* lineages of it at the target.
    """
    w = _Writer()
    last = 2 + levels
    w.gene("A", [(1, 1, 2)]).gene("B", [(1, 3, 9)])
    w.transcript("T0.1", "A.1", range(1, 3))
    events = []
    names = ["T0"]
    for level in range(levels):
        release = 2 + level
        following = []
        for name in names:
            for branch in "ab":
                new = f"{name}{branch}"
                held = range(release + 1, 10) if level == levels - 1 else range(release + 1, release + 2)
                w.transcript(f"{new}.1", "B.1", held)
                events.append((f"{name}.1", f"{new}.1", release, 0.9))
                following.append(new)
        names = following
    assert last <= 9
    return _with_part_events(w, events)


def test_the_budget_counts_the_lineages_of_a_part_and_stops_at_the_same_state_every_time():
    """The content's work is counted in the lineages it carries, so a budget stops it at one count on every run.

    A part whose record forks at every event has a number of lineages that doubles with each event, while the ids whose
    records are read grow only by the ids. Fails where only the ids read are counted (the count would stay near the
    number of ids while the work doubles: the budget of states did not bound a search of seventeen seconds).
    """
    from idtrack.errors import SearchBudgetExceededError
    from idtrack.settings import SearchSettings

    counts = []
    for levels in (2, 4, 6):
        graph = _forking(levels)
        spent = []
        said = content.content(graph, "A.1", 2, 9, spent.append)
        lineages = 2**levels
        assert sum(len(row.events) for row in said.rows) >= levels  # the lineages reach the target
        assert sum(spent) >= lineages  # every lineage looked up at the target is counted
        counts.append(sum(spent))
        assert counts[-1] == sum(_spent(graph))  # the same count on a second run
    assert counts[2] > 3 * counts[1] > 9 * counts[0]  # the count follows the lineages, not the ids read
    graph = _forking(6)
    api = API(graph, search=SearchSettings(budget_states=40))
    stopped = []
    for _ in range(3):
        try:
            api.convert("A.1", from_release=2)
        except SearchBudgetExceededError as error:
            stopped.append((error.states, error.seconds, str(error)))
    assert len(stopped) == 3 and len(set(stopped)) == 1  # the same state, and the same words, on every run
    assert stopped[0][0] > 40 and stopped[0][1] is None and " s (" not in stopped[0][2]
    whole = API(graph).convert("A.1", from_release=2)  # within the default budget the same search ends
    assert {row.gene for row in whole.evidence} == {"B.1"}


def _spent(graph) -> list[int]:
    spent: list[int] = []
    content.content(graph, "A.1", 2, 9, spent.append)
    return spent

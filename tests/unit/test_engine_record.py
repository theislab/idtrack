"""The statement of Ensembl's gene record (:py:mod:`idtrack.engine.record`) and the answer's ``record_answer``.

Graphs written by hand (releases 1 to 9; assembly 37 serves 1 to 4, 38 serves 5 to 9), each test named for the rule it
proves: a score is compared only inside one fork, never multiplied along a walk; a later change of version never enters
a comparison between two genes; a branch that reaches nothing does not win; a merge read backward is a fork; the
record's answer is present on every result where a gene was read. Each test says the plausible wrong version it fails
under.
"""

from __future__ import annotations

import pytest

from idtrack import API
from idtrack.engine import defaults, record
from tests.unit.test_explained_path import _Writer


def _frozen(w: _Writer):
    return w.graph.freeze()


def _copy_family() -> _Writer:
    """A gene that splits into two copies, the right one's id then changing version (the histone case's shape).

    ``A.1`` (1 to 4) splits at 4 into ``B.1`` (score 0.919355) and ``C.1`` (0.912281); ``B.1`` changes version at 6
    (0.99), so the product along ``B``'s walk (0.910161) falls below ``C``'s.
    """
    w = _Writer()
    w.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 6), (2, 7, 9)], scores={1: 0.99}).gene("C", [(1, 5, 9)])
    w.event("A.1", "B.1", 4, 0.919355).event("A.1", "C.1", 4, 0.912281)
    return w


def test_fork_score_is_compared_only_inside_its_fork(monkeypatch):
    """The branch of the higher score at the fork is preferred, whatever later events of its own id score.

    The preference orders the listing of a tie and chooses nothing (rule E), unless the comparison that may change it
    says so (:py:data:`idtrack.engine.defaults.FORK_SCORE_CHOOSES`). Fails under the product of scores along a walk (it
    prefers ``C.1``: 0.912 against 0.919 * 0.99).
    """
    graph = _frozen(_copy_family())
    found = record.walk(graph, "A.1", 3, 9)
    assert found.genes == ("B.2", "C.1")
    assert found.preferred == frozenset({"B.2"})
    result = API(graph).convert("A", from_release=3)
    assert (result.status, result.genes, result.decided_by) == ("tie", ("B.2", "C.1"), "tie")
    assert result.record_answer == ("B.2", "C.1")
    monkeypatch.setattr(defaults, "FORK_SCORE_CHOOSES", True)
    assert API(graph).convert("A", from_release=3).genes == ("B.2",)


def test_scores_are_never_multiplied_across_forks(monkeypatch):
    """Two forks on a walk are judged one by one: the first fork's branch is kept, then the second fork's.

    ``A.1`` splits at 2 into ``B.1`` (0.6) and ``C.1`` (0.55); ``B.1`` splits at 5 into ``D.1`` (0.9) and ``E.1`` (0.1).
    Fails under the product (``C.1`` 0.55 against ``D.1`` 0.54).
    """
    w = _Writer()
    w.gene("A", [(1, 1, 2)]).gene("B", [(1, 3, 5)]).gene("C", [(1, 3, 9)]).gene("D", [(1, 6, 9)]).gene("E", [(1, 6, 9)])
    w.event("A.1", "B.1", 2, 0.6).event("A.1", "C.1", 2, 0.55).event("B.1", "D.1", 5, 0.9).event("B.1", "E.1", 5, 0.1)
    graph = _frozen(w)
    found = record.walk(graph, "A.1", 1, 9)
    assert found.genes == ("C.1", "D.1", "E.1")
    assert found.preferred == frozenset({"D.1"})
    # rule E: the score chooses none, and orders the tie (the branch the record prefers first)
    assert API(graph).convert("A", from_release=1).genes == ("D.1", "C.1", "E.1")
    monkeypatch.setattr(defaults, "FORK_SCORE_CHOOSES", True)
    assert API(graph).convert("A", from_release=1).genes == ("D.1",)


def test_a_branch_that_reaches_nothing_does_not_win_its_fork():
    """Among a fork's branches only those that reach the target release are compared.

    ``A.1`` splits at 2 into ``B.1`` (0.9, retired at 4) and ``C.1`` (0.1, alive). Fails where the fork's top score is
    taken whatever becomes of it (nothing would be preferred).
    """
    w = _Writer()
    w.gene("A", [(1, 1, 2)]).gene("B", [(1, 3, 4)]).gene("C", [(1, 3, 9)])
    w.event("A.1", "B.1", 2, 0.9).event("A.1", "C.1", 2, 0.1)
    found = record.walk(_frozen(w), "A.1", 1, 9)
    assert found.genes == ("C.1",)
    assert found.preferred == frozenset({"C.1"})


def test_branches_of_equal_score_are_all_preferred():
    """A fork whose branches score alike prefers them all: the record does not choose between them.

    Fails where a tie of scores is broken by the order of the events.
    """
    w = _Writer()
    w.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    w.event("A.1", "B.1", 4, 0.5).event("A.1", "C.1", 4, 0.5)
    found = record.walk(_frozen(w), "A.1", 2, 9)
    assert found.preferred == frozenset({"B.1", "C.1"})


def test_a_branch_without_a_score_ranks_below_a_scored_one_of_its_fork():
    """Ensembl writes no score where it measured nothing: such a branch is below every scored branch of its fork.

    Fails where a missing score counts as a high score, or as no comparison at all.
    """
    w = _Writer()
    w.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    w.event("A.1", "B.1", 4, float("nan")).event("A.1", "C.1", 4, 0.05)
    found = record.walk(_frozen(w), "A.1", 2, 9)
    assert found.preferred == frozenset({"C.1"})


def test_an_event_outside_any_fork_is_not_compared():
    """A replacement of one id by one other id is no fork: its score, scored or not, is compared with nothing.

    ``A.1`` is replaced at 2 by ``B.1`` without a score; ``B.1`` splits at 5 into ``C.1`` (0.4) and ``D.1`` (0.3).
    Fails where a missing score on the way ranks the whole walk (as the count of steps without a score did).
    """
    w = _Writer()
    w.gene("A", [(1, 1, 2)]).gene("B", [(1, 3, 5)]).gene("C", [(1, 6, 9)]).gene("D", [(1, 6, 9)])
    w.event("A.1", "B.1", 2, float("nan")).event("B.1", "C.1", 5, 0.4).event("B.1", "D.1", 5, 0.3)
    found = record.walk(_frozen(w), "A.1", 1, 9)
    assert found.preferred == frozenset({"C.1"})
    assert [event.score for event in found.walks["C.1"]] == [None, 0.4]


def test_a_merge_read_backward_is_a_fork(monkeypatch):
    """Walking to an earlier release, the genes merged into one are its branches, compared by the merge's scores.

    ``A.1`` (0.9) and ``D.1`` (0.5) merge at 4 into ``B.1``. Read backward from 9 to 3, the record names both and
    prefers ``A.1``. Fails where the backward walk reads fork groups (each of the two events is its own fork there).
    """
    w = _Writer()
    w.gene("A", [(1, 1, 4)]).gene("D", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
    w.event("A.1", "B.1", 4, 0.9).event("D.1", "B.1", 4, 0.5)
    graph = _frozen(w)
    found = record.walk(graph, "B.1", 9, 3)
    assert found.genes == ("A.1", "D.1")
    assert found.preferred == frozenset({"A.1"})
    assert API(graph).convert("B.1", from_release=9, to_release=3).genes == ("A.1", "D.1")
    monkeypatch.setattr(defaults, "FORK_SCORE_CHOOSES", True)
    assert API(graph).convert("B.1", from_release=9, to_release=3).genes == ("A.1",)


def test_the_walk_is_the_one_of_fewest_events():
    """The walk given to each gene is the one of fewest events, then the least sequence of (new release, new id).

    ``A.1`` reaches ``C.1`` at once (at 2) and through ``B.1`` (at 2, then at 5). Fails where the walk of the higher
    product or the first found is given.
    """
    w = _Writer()
    w.gene("A", [(1, 1, 2)]).gene("B", [(1, 3, 5)]).gene("C", [(1, 3, 9)])
    w.event("A.1", "C.1", 2, 0.2).event("A.1", "B.1", 2, 0.9).event("B.1", "C.1", 5, 1.0)
    found = record.walk(_frozen(w), "A.1", 1, 9)
    assert [(event.old, event.new) for event in found.walks["C.1"]] == [("A.1", "C.1")]


def test_the_own_id_listed_at_the_target_is_named_without_an_event():
    """Asked at the release read, the record names the gene itself, with an empty walk (rule G's table)."""
    graph = _frozen(_copy_family())
    found = record.walk(graph, "B.1", 5, 5)
    assert found.genes == ("B.1",)
    assert found.listed == ("B.1",)
    assert found.walks["B.1"] == ()


def test_record_answer_is_on_every_result_where_a_gene_was_read():
    """``record_answer``: the record's genes where a gene was read, empty where it names none, ``None`` otherwise.

    Fails where the field is left to the engines that state it, or where an answer through a shared identifier is
    written into it.
    """
    w = _copy_family()
    w.gene("E", [(1, 1, 4)]).gene("F", [(1, 6, 9)])
    w.xref("123", "E.1", "EntrezGene", range(1, 5)).xref("123", "F.1", "EntrezGene", range(6, 10))
    w.gene("R", [(1, 1, 3)])
    api = API(_frozen(w))
    assert api.convert("E.1", from_release=2).record_answer == ()  # answered through a shared identifier only
    assert api.convert("E.1", from_release=2).genes == ("F.1",)
    assert api.convert("R.1", from_release=2).record_answer == ()  # retired: unresolved
    assert api.convert("R.1", from_release=2).status == "unresolved"
    assert api.convert("NOT_AN_ID").record_answer is None
    assert api.convert("C.1").record_answer == ("C.1",)


@pytest.mark.parametrize("target", [1, 3, 4])
def test_the_record_reads_both_directions_with_one_walk(target):
    """Rule H: walking to an earlier release reads the same events from their new side."""
    graph = _frozen(_copy_family())
    found = record.walk(graph, "C.1", 9, target)
    assert found.genes == (("A.1",) if target <= 4 else ())

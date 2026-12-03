"""The default reading makes each other meaning's reading once, and only as far as its listing reads it.

A string's other meanings are each read at a release (:py:func:`idtrack.dating.read_by_meanings`); the reading at one
release is made once per string and kept for the call, and is made as the answer alone (its genes, its reading and its
match: what the listing of another meaning reads), without its path, notes or the readings beside it. Neither may change
a result: each string of the world is answered alike with every reading made whole, and no reading is made twice.
"""

from __future__ import annotations

import collections
import os

import pytest

from idtrack import API
from idtrack.build.builder import GraphMaker
from tests.unit.test_default_reading import DISPLAYED, RELEASES, world

STRINGS = ("RN", "MOVED", "ONE", "STAY", "LATE", "ALIAS", "SAME", "TWICE", "BOTH", "ENSSSCG1", "ENSSSCG2.1", "NOTHING")


@pytest.fixture
def api(monkeypatch, tmp_path) -> API:
    """The default reading's world, with ``BOTH``: two meanings that hold over the same releases.

    ``BOTH`` is G1's name in one database and G3's in another at 110 to 112, and G2's from 113: read at the target as
    G2's, its two other meanings hold at no release alone, so each is read at its last release, 112, where the string
    reads as the tie of G1 and G3.
    """
    os.makedirs(tmp_path, exist_ok=True)
    w = world()
    for r in RELEASES:
        if r <= 112:
            w.externals[r] += [
                ("ENSSSCG1.1", "BOTH", "Clone_based_vega_gene", 111),
                ("ENSSSCG3.1", "BOTH", DISPLAYED, 111),
            ]
        else:
            w.externals[r].append(("ENSSSCG2.1", "BOTH", DISPLAYED, 111))
    w.install(monkeypatch)
    return API(GraphMaker(w.manager(tmp_path, 111)).construct_graph())


def _answers(api: API) -> list[dict]:
    return [api.convert(s).to_dict() for s in STRINGS] + [r.to_dict() for r in api.convert_many(list(STRINGS))]


def test_other_meanings_read_whole_give_the_same_results(api, monkeypatch):
    """Every result equals the result made with every reading of another meaning made as a whole answer.

    Fails if the reading of another meaning made without its path, notes and readings beside it lists other genes,
    another reading or another match than the whole answer would.
    """
    made = _answers(api)
    answer = API._answer

    def as_whole(self, *args, whole=True, **kwargs):
        return answer(self, *args, **kwargs)

    monkeypatch.setattr(API, "_answer", as_whole)
    assert _answers(api) == made
    both = api.convert("BOTH")
    assert {c.gene for c in both.candidates if c.best} == {"ENSSSCG2.1"}
    assert [o.genes for o in both.other_readings] == [("ENSSSCG1.1", "ENSSSCG3.1")]  # both read at 112: one tie


@pytest.mark.parametrize("string", STRINGS)
def test_a_string_is_read_once_at_each_release(api, monkeypatch, string):
    """In one call, the string is read at most once at each release (the answer's and its other meanings').

    Fails if two meanings read at one release are each converted there.
    """
    read: collections.Counter = collections.Counter()
    answer = API._answer

    def counted(self, identifier, reading, from_release, *args, **kwargs):
        read[(reading.text, from_release)] += 1
        return answer(self, identifier, reading, from_release, *args, **kwargs)

    monkeypatch.setattr(API, "_answer", counted)
    api.convert(string)
    assert read and max(read.values()) == 1

"""The look-ups a loaded graph makes faster: kept or made afresh, read through an index or by a search, the same.

A table of places keeps the places of the nodes read last (:py:meth:`idtrack.graph.store._Places.of_node`), finds a
node's rows through offsets made with it, and holds the set of the nodes with a place on the mitochondrial genome; the
holders of a part find a part's rows through offsets too. On the graphs of real organisms built from the cut tables of
``tests/data/real``: every node's places read through the kept look-up are those made afresh, the offsets give the rows
a binary search gives, the set holds exactly the nodes with such a place, and conversions answer the same, in every
field, whether the kept places were made by the same conversions in another order or not made at all.
"""

from __future__ import annotations

import copy
import pickle  # noqa: S403 - a table pickled and read back by the test itself

import pytest

from idtrack.graph.genes import MITOCHONDRIAL
from idtrack.graph.store import _range, _rows_at
from tests._real_tables import ORGANISMS, SNAPSHOT, tables_path

AVAILABLE = [organism for organism in ORGANISMS if tables_path(organism).is_file()]


def _tables(api):
    store = api.graph._frozen()
    return store, (store.places, store.carried)


@pytest.mark.parametrize("organism", AVAILABLE)
def test_the_places_kept_are_the_places_made_afresh(real_world, organism):
    """Every node's places, read twice through the kept look-up, are the places made from the table's rows."""
    store, tables = _tables(real_world(organism).api)
    for table in tables:
        for node in range(store.n):
            made = table._of_node(node)
            assert table.of_node(node) == made
            assert table.of_node(node) == made  # the second read is the kept one


@pytest.mark.parametrize("organism", AVAILABLE)
def test_answers_do_not_depend_on_the_places_kept(real_world, organism):
    """Conversions answer the same, every field, with the places kept by the same conversions in reverse or by none."""
    world = real_world(organism)
    api = world.api
    _, tables = _tables(api)
    releases = sorted(world.backbone)
    queries = [(gene, release) for release in (releases[0], SNAPSHOT) for gene in sorted(world.genes_at(release))[:40]]
    for table in tables:
        table._recent.cache_clear()
    cold = [api.convert(gene, from_release=release).to_dict() for gene, release in queries]
    warm = [api.convert(gene, from_release=release).to_dict() for gene, release in reversed(queries)][::-1]
    assert warm == cold
    for table in tables:
        table._recent.cache_clear()
    assert [api.convert(gene, from_release=release).to_dict() for gene, release in queries] == cold


@pytest.mark.parametrize("organism", AVAILABLE)
def test_a_table_of_places_is_copied_and_pickled_without_its_kept_places(real_world, organism):
    """A copy or a pickle of a table reads the same places and keeps its own."""
    store, tables = _tables(real_world(organism).api)
    for table in tables:
        for other in (copy.deepcopy(table), pickle.loads(pickle.dumps(table))):  # noqa: S301 - a pickle made here
            assert other._recent is not table._recent
            assert [other.of_node(node) for node in range(store.n)] == [table.of_node(node) for node in range(store.n)]


@pytest.mark.parametrize("organism", AVAILABLE)
def test_offsets_give_the_rows_a_binary_search_gives(real_world, organism):
    """For every node and one past the last, the rows of places, carried places and part holders found both ways."""
    store, tables = _tables(real_world(organism).api)
    holders = store.part_holders
    for column, offsets in [(t.node, t.offsets) for t in tables] + [(holders.part, holders.part_offsets)]:
        for node in range(store.n + 1):
            assert range(*_rows_at(offsets, node)) == range(*_range(column, node)), node


@pytest.mark.parametrize("organism", AVAILABLE)
def test_the_mitochondrial_set_holds_the_nodes_with_a_mitochondrial_place(real_world, organism):
    """The set a table of places holds is the nodes one of whose places lies on the mitochondrial genome."""
    store, tables = _tables(real_world(organism).api)
    for table in tables:
        expected = {node for node in range(store.n) if any(p.kind == MITOCHONDRIAL for p in table._of_node(node))}
        assert table.mitochondrial == expected

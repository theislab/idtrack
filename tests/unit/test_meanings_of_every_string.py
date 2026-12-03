"""The meanings of every string: the stored table's rows, and the same rule computed where the table holds no rows.

``TheGraph.meanings`` answers for every string a graph links: the rows of the stored table (label databases and their
synonyms, :py:func:`idtrack.build.stored.meanings`); in another database, the string's record where it is that
database's record (a key of the graph), else the stored table's own second rule (the gene stable ids that carry it,
grouped by Ensembl's history or an identical place) computed from the graph's look-ups. Tested on the graphs of the cut
real tables (``tests/data/real``), built by the production code.
"""

from __future__ import annotations

import pytest

from idtrack import ids
from tests._real_tables import ORGANISMS, tables_path

ORGANISMS_CUT = [o for o in ORGANISMS if tables_path(o).is_file()]


@pytest.mark.parametrize("organism", ORGANISMS_CUT)
def test_the_computed_rule_gives_every_stored_meaning_without_a_record(organism, real_world):
    """For every label and database whose stored meanings carry no record, the computed rule gives them row for row.

    Fails if the computed rule groups gene ids otherwise than the build (history in one direction only, places carried
    left out, parts' holders left out) or names a meaning by another gene than the least at its first release.
    """
    graph = real_world(organism).built.graph
    store = graph._frozen()
    table = store.meanings
    stored: dict[tuple[str, str], list] = {}
    labels = sorted(set(table.label.tolist()))
    for node in labels[:: max(1, len(labels) // 3000)]:  # a spread of about 3,000 labels
        label = store.names[node]
        for meaning in graph.meanings(label):
            stored.setdefault((label, meaning.database), []).append(meaning)
    compared = 0
    for (label, database), rows in sorted(stored.items()):
        if any(m.key is not None for m in rows):
            continue
        computed = graph._meanings_beyond_rows(label, set(), database)
        assert [(m.database, m.key, m.gene, m.releases) for m in computed] == [
            (m.database, m.key, m.gene, m.releases) for m in rows
        ], (label, database)
        compared += 1
    assert compared > 50


@pytest.mark.parametrize("organism", ORGANISMS_CUT)
def test_every_linked_string_has_meanings(organism, real_world):
    """A string the graph links in any database has meanings; a record of a database is one meaning in it.

    Fails if a name that only a database outside the stored table files (a clone-based name) has none, or if a
    database's record is split by the genes that held it (one record is one meaning, whatever gene held it).
    """
    graph = real_world(organism).built.graph
    store = graph._frozen()
    externals = [n for n in store.names if graph.node_type(n) == ids.EXTERNAL and graph.xref_edges(n)]
    assert externals
    records = 0
    for name in externals[:: max(1, len(externals) // 2000)]:
        found = graph.meanings(name)
        assert found or not any(
            graph.node_type(t) in (ids.GENE, ids.ENSEMBL_TYPE["transcript"], ids.ENSEMBL_TYPE["translation"])
            for t, _c in graph.xref_edges(name)
        ), name
        by_database: dict[str, list] = {}
        for meaning in found:
            by_database.setdefault(meaning.database, []).append(meaning)
        for database, rows in by_database.items():
            if any(m.key is not None and m.key.accession == name and m.key.database == database for m in rows):
                assert len(rows) == 1, (name, database)
                records += 1
    assert records > 0

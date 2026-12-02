"""One graph written by hand for the reports' tests (a join, a crosswalk, a vocabulary map): every class at a known place.

Releases 1 to 9; assembly 37 serves 1 to 4, 38 serves 5 to 9 (the writer of :py:mod:`tests.unit.test_explained_path`).
A list of the earlier releases is read at 3, one of the later at 8, and the target is 9.
"""

from __future__ import annotations

from idtrack.graph import TheGraph
from tests.unit.test_explained_path import _Writer

ALL = range(1, 10)
EARLY, LATE = range(1, 5), range(5, 10)


def e(number: int) -> str:
    """The gene id of a number, in Ensembl's form (``ENSG00000000001``)."""
    return f"ENSG{number:011d}"


def v(number: int) -> str:
    """The first version of a gene id (``ENSG00000000001.1``)."""
    return f"{e(number)}.1"


def report_graph() -> TheGraph:
    """Return the graph (frozen).

    - ``e1`` lives throughout, symbol ``KEEP``; ``e12`` (``ONLYA``) and ``e13`` (``ONLYB``) too.
    - ``e2`` (1 to 4, ``OLDR``) is replaced by ``e3`` (5 to 9, ``NEWR``) at 4.
    - ``e4`` and ``e5`` live throughout; HGNC gives ``SWAP`` to ``e4`` at 1 to 4 and to ``e5`` at 5 to 9.
    - ``e7`` (1 to 4, ``MRG7``) merges at 4 into ``e6`` (throughout, ``MRG``).
    - ``e8`` (1 to 4, ``SPL``) splits at 4 into ``e9`` (``SPLA``) and ``e10`` (``SPLB``), both new at 5.
    - ``e11`` (1 to 4, ``GONE``) is retired at 4 with no successor.
    - ``e14`` (``UNQ``) and ``e15`` (``UNQ-2``, a name of its own) live throughout.
    - ``e16`` (1 to 4) is retired; its transcript ``T16.1`` is held from 5 by ``e17`` (new at 5): the content.
    - ``e18`` (1 to 4) is retired; its two transcripts are held from 5 by ``e19`` and ``e20``, one each: a tie of the
      content.
    - ``e21`` (1 to 4) and ``e22`` (6 to 9) carry the EntrezGene id ``321``: a shared identifier.
    """
    w = _Writer()
    w.gene(e(1), [(1, 1, 9)]).xref("KEEP", v(1), "HGNC Symbol", ALL)
    w.gene(e(12), [(1, 1, 9)]).xref("ONLYA", v(12), "HGNC Symbol", ALL)
    w.gene(e(13), [(1, 1, 9)]).xref("ONLYB", v(13), "HGNC Symbol", ALL)
    w.gene(e(2), [(1, 1, 4)]).gene(e(3), [(1, 5, 9)]).event(v(2), v(3), 4, 0.9)
    w.xref("OLDR", v(2), "HGNC Symbol", EARLY).xref("NEWR", v(3), "HGNC Symbol", LATE)
    w.gene(e(4), [(1, 1, 9)]).gene(e(5), [(1, 1, 9)])
    w.xref("SWAP", v(4), "HGNC Symbol", EARLY).xref("SWAP", v(5), "HGNC Symbol", LATE)
    w.gene(e(6), [(1, 1, 9)]).gene(e(7), [(1, 1, 4)]).event(v(7), v(6), 4, 0.8)
    w.xref("MRG", v(6), "HGNC Symbol", ALL).xref("MRG7", v(7), "HGNC Symbol", EARLY)
    w.gene(e(8), [(1, 1, 4)]).gene(e(9), [(1, 5, 9)]).gene(e(10), [(1, 5, 9)])
    w.event(v(8), v(9), 4, 0.6).event(v(8), v(10), 4, 0.4)
    w.xref("SPL", v(8), "HGNC Symbol", EARLY).xref("SPLA", v(9), "HGNC Symbol", LATE)
    w.xref("SPLB", v(10), "HGNC Symbol", LATE)
    w.gene(e(11), [(1, 1, 4)]).xref("GONE", v(11), "HGNC Symbol", EARLY)
    w.gene(e(14), [(1, 1, 9)]).xref("UNQ", v(14), "HGNC Symbol", ALL)
    w.gene(e(15), [(1, 1, 9)]).xref("UNQ-2", v(15), "HGNC Symbol", ALL)
    w.gene(e(16), [(1, 1, 4)]).gene(e(17), [(1, 5, 9)])
    w.transcript("ENST00000000016.1", v(16), EARLY).transcript("ENST00000000016.1", v(17), LATE)
    w.gene(e(18), [(1, 1, 4)]).gene(e(19), [(1, 5, 9)]).gene(e(20), [(1, 5, 9)])
    w.transcript("ENST00000000181.1", v(18), EARLY).transcript("ENST00000000182.1", v(18), EARLY)
    w.transcript("ENST00000000181.1", v(19), LATE).transcript("ENST00000000182.1", v(20), LATE)
    w.gene(e(21), [(1, 1, 4)]).gene(e(22), [(1, 6, 9)])
    w.xref("321", v(21), "EntrezGene", EARLY).xref("321", v(22), "EntrezGene", range(6, 10))
    return w.graph.freeze()

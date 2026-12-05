"""Graphs by name (:py:mod:`idtrack.catalogue`): the catalogue, the names, fetching, and the tool that writes it.

The released graph of these tests is the graph of pig built from its cut tables, written into a catalogue of the
test's own by ``tools/make_catalogue.py`` (as a release writes the shipped one) and served from a mirror folder or
from a local HTTP server: nothing leaves the machine.
"""

from __future__ import annotations

import dataclasses
import functools
import http.server
import json
import os
import shutil
import socket
import threading
from pathlib import Path

import pytest

import idtrack
from idtrack import catalogue
from idtrack.errors import (
    GraphFileError,
    GraphMismatchError,
    IntegrityError,
    InvalidArgumentError,
    UnknownOrganismError,
    UnknownReleaseError,
)
from idtrack.graph import GRAPH_FORMAT_VERSION
from tests._real_tables import SNAPSHOT, tables_path
from tests._tools import TOOLS, load_tool

PIG = "sus_scrofa"
needs_pig_tables = pytest.mark.skipif(not tables_path(PIG).is_file(), reason="the cut pig tables are not available")
needs_tools = pytest.mark.skipif(not TOOLS.is_dir(), reason="tools/ is not beside the tests")


def test_the_shipped_catalogue_is_well_formed() -> None:
    """The shipped catalogue reads whole: each entry names its graph's file, a digest and an address of its own."""
    listed = catalogue.catalogue()
    assert listed.path == catalogue.CATALOGUE_FILE
    assert listed.graphs, "the shipped catalogue lists no graph"
    for entry in listed.graphs:
        assert entry.addresses[0].startswith("https://github.com/theislab/")
        assert entry.addresses[0].endswith("/" + entry.file)
        assert entry.organism in idtrack.organisms.supported_organisms()
    assert len({e.digest for e in listed.graphs}) == len(listed.graphs)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("human", ("organism", ("homo_sapiens", None))),
        ("Homo sapiens@110", ("organism", ("homo_sapiens", 110))),
        ("pig@115", ("organism", (PIG, 115))),
        ("f922779314f8", ("digest", "f922779314f8")),
        ("graph_x.npz", ("path", "graph_x.npz")),
        ("some/folder/graph", ("path", "some/folder/graph")),
    ],
)
def test_a_name_is_a_path_a_digest_or_an_organism(name, expected) -> None:
    """The forms of a graph's name, told apart by their form alone."""
    assert catalogue.parse_name(name) == expected


def test_a_name_of_no_form_is_refused() -> None:
    """A short hexadecimal string is no digest (too short to be one graph's), and names no organism either."""
    with pytest.raises(UnknownOrganismError):
        catalogue.parse_name("f9227793")
    with pytest.raises(InvalidArgumentError, match="names no graph"):
        catalogue.parse_name("@115")


def test_the_repository_comes_from_the_argument_the_variable_or_the_default(monkeypatch) -> None:
    """The argument first, then ``IDTRACK_REPOSITORY``, then ``idtrack_cache``."""
    monkeypatch.delenv(catalogue.REPOSITORY_VARIABLE, raising=False)
    assert catalogue.repository() == catalogue.DEFAULT_REPOSITORY
    monkeypatch.setenv(catalogue.REPOSITORY_VARIABLE, "/data/graphs")
    assert catalogue.repository() == "/data/graphs"
    assert catalogue.repository("here") == "here"


def test_a_damaged_catalogue_is_refused(tmp_path) -> None:
    """Another layout, a missing key, a wrong digest or a file name of another graph: the catalogue is not read."""
    path = tmp_path / "catalogue.json"
    path.write_text(json.dumps({"catalogue_format": 99, "graphs": []}))
    with pytest.raises(IntegrityError, match="layout 99"):
        catalogue.read_catalogue(str(path))
    entry = catalogue.catalogue().graphs[0].to_dict()
    damages: tuple[dict, ...] = (
        {"digest": "abc"},
        {"file": "graph_mus_musculus_assembly39_min48_max115.npz"},
        {"addresses": []},
    )
    for damage in damages:
        path.write_text(json.dumps({"catalogue_format": 1, "graphs": [{**entry, **damage}]}))
        with pytest.raises(IntegrityError, match="damaged"):
            catalogue.read_catalogue(str(path))
    path.write_text(json.dumps({"catalogue_format": 1, "graphs": [{k: v for k, v in entry.items() if k != "size"}]}))
    with pytest.raises(IntegrityError, match="must have the keys"):
        catalogue.read_catalogue(str(path))
    path.write_text(json.dumps({"catalogue_format": 1, "graphs": [entry, entry]}))
    with pytest.raises(IntegrityError, match="twice"):
        catalogue.read_catalogue(str(path))


# ----------------------------------------------------------------------------------------------------------------------
# A released graph of the tests: pig from its cut tables


@pytest.fixture
def released(real_world, tmp_path, monkeypatch):
    """A released graph of the tests: the cut pig graph in a mirror folder, in the catalogue the package ships.

    The catalogue is written by the tool; the repository, empty, is named by the environment.
    """
    world = real_world(PIG)
    built = idtrack.API.graph_path(PIG, SNAPSHOT, world.repository)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    shutil.copyfile(built, mirror / os.path.basename(built))
    tool = load_tool("make_catalogue")
    entry = tool.entry_of(str(mirror / os.path.basename(built)), ("https://example.org/v0/" + os.path.basename(built),))
    path = tmp_path / "released_graphs.json"
    catalogue.write_catalogue(str(path), [entry])
    listed = catalogue.read_catalogue(str(path))
    monkeypatch.setattr(catalogue, "_shipped", lambda: listed)
    repository = tmp_path / "repository"
    monkeypatch.setenv(catalogue.REPOSITORY_VARIABLE, str(repository))
    return type("Released", (), {"entry": entry, "mirror": mirror, "repository": repository, "listed": listed})


@needs_pig_tables
@needs_tools
def test_a_fetch_from_a_mirror_folder_is_checked_by_its_digest_and_kept(released) -> None:
    """The file arrives under its name with the catalogue's digest; a second fetch keeps it and downloads nothing."""
    entry = catalogue.released_graph("pig")
    assert entry == released.entry and entry.graph_format == GRAPH_FORMAT_VERSION
    fetched = catalogue.fetch(entry, None, str(released.mirror))
    assert fetched.path == str(released.repository / entry.file)
    assert fetched.identical_bytes and fetched.address == str(released.mirror / entry.file)
    assert catalogue.computed_digest(fetched.path) == entry.digest
    assert sorted(os.listdir(released.repository)) == [entry.file]  # no temporary file is left
    again = catalogue.fetch(entry, None, "file://" + str(released.mirror))
    assert again.address is None and again.path == fetched.path


@needs_pig_tables
@needs_tools
def test_a_file_of_another_content_is_refused_and_nothing_is_left(released) -> None:
    """A mirror that serves a file of another digest: the fetch fails, and the repository holds no file of it."""
    other = dataclasses.replace(released.entry, digest="0" * 64)
    with pytest.raises(GraphMismatchError, match="could not be fetched: .*gives the digest"):
        catalogue.fetch(other, None, str(released.mirror))
    assert os.listdir(released.repository) == []
    with pytest.raises(GraphFileError, match="no file"):
        catalogue.fetch(released.entry, None, str(released.mirror / "missing"))


@pytest.fixture
def http_mirror(released):
    """The mirror folder served over HTTP on this machine (a server of the standard library, in a thread)."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(released.mirror))
    handler.log_message = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@needs_pig_tables
@needs_tools
def test_a_fetch_over_http_tries_the_addresses_in_order(released, http_mirror) -> None:
    """An address that answers 404 is named and passed; the next one serves the graph."""
    entry = dataclasses.replace(
        released.entry,
        addresses=(f"{http_mirror}/missing/{released.entry.file}", f"{http_mirror}/{released.entry.file}"),
    )
    fetched = catalogue.fetch(entry, None)
    assert fetched.address == f"{http_mirror}/{entry.file}" and fetched.identical_bytes
    assert len(fetched.failures) == 1 and "404" in fetched.failures[0]
    assert catalogue.computed_digest(fetched.path) == entry.digest


@needs_pig_tables
@needs_tools
def test_names_resolve_in_the_repository_without_the_network(released, monkeypatch) -> None:
    """Organism, organism@release, digest and path name the fetched graph; no connection is opened to resolve or load."""
    entry = released.entry
    catalogue.fetch(entry, None, str(released.mirror))
    path = str(released.repository / entry.file)

    def refuse(*args, **kwargs):
        raise AssertionError("a connection was opened")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    for name in ("pig", f"sus_scrofa@{SNAPSHOT}", entry.digest[:12], entry.digest, path):
        assert catalogue.resolve(name) == path, name
    api = idtrack.API.open("pig")
    assert api.graph.record.content_digest == entry.digest
    assert [row["state"] for row in catalogue.states()] == ["present"]


@needs_pig_tables
@needs_tools
def test_a_graph_not_in_the_repository_names_the_command_that_fetches_it(released) -> None:
    """Resolving never downloads: the error says how to get the graph."""
    with pytest.raises(GraphFileError, match=f"idtrack fetch sus_scrofa@{SNAPSHOT}"):
        idtrack.API.open("pig")
    with pytest.raises(GraphFileError, match="lists no released graph of sus_scrofa at 114.*idtrack build"):
        catalogue.resolve("pig@114")
    with pytest.raises(UnknownReleaseError, match="lists no released graph of sus_scrofa at 114"):
        catalogue.released_graph("pig", 114)
    with pytest.raises(InvalidArgumentError, match="fits no released graph"):
        catalogue.released_graph(digest="0" * 12)
    with pytest.raises(InvalidArgumentError, match="not both"):
        catalogue.released_graph("pig", digest=released.entry.digest)


@needs_pig_tables
@needs_tools
def test_another_graph_under_the_released_name_is_never_taken_for_it(released) -> None:
    """A file under the released graph's name that records another digest: no name opens it, no fetch replaces it."""
    released.repository.mkdir()
    target = released.repository / released.entry.file
    shutil.copyfile(released.mirror / released.entry.file, target)
    entry = dataclasses.replace(released.entry, digest="1" * 64)
    listed = catalogue.Catalogue((entry,), "test")
    with pytest.raises(GraphMismatchError, match="it is another graph"):
        catalogue.resolve("pig", listed=listed)
    with pytest.raises(GraphMismatchError, match="not replaced"):
        catalogue.fetch(entry, None, str(released.mirror))
    assert catalogue.computed_digest(str(target)) == released.entry.digest
    rows = catalogue.states(listed=listed)
    assert [(row["state"], row["digest"]) for row in rows] == [
        ("other_graph", entry.digest),
        ("not_listed", released.entry.digest),
    ]
    assert rows[1]["file"] == str(target)


@needs_pig_tables
@needs_tools
def test_a_graph_under_the_name_of_an_entry_of_another_format_is_listed_as_the_repositorys(released) -> None:
    """The repository's graph under the name of an entry this version cannot read is listed as its own, with its digest.

    A file counts as an entry's only when its content is the entry's. Fails if the entry's name hides the graph the
    repository holds (it opens by the name of its organism, so ``idtrack graphs`` must list it).
    """
    released.repository.mkdir()
    target = released.repository / released.entry.file
    shutil.copyfile(released.mirror / released.entry.file, target)
    older = dataclasses.replace(released.entry, graph_format=GRAPH_FORMAT_VERSION - 1, digest="2" * 64)
    listed = catalogue.Catalogue((older,), "test")
    assert catalogue.resolve("pig", listed=listed) == str(target)
    rows = catalogue.states(listed=listed)
    assert [(row["state"], row["digest"], row["file"]) for row in rows] == [
        ("not_readable", older.digest, str(target)),
        ("not_listed", released.entry.digest, str(target)),
    ]
    same = dataclasses.replace(released.entry, graph_format=GRAPH_FORMAT_VERSION - 1)
    assert [row["state"] for row in catalogue.states(listed=catalogue.Catalogue((same,), "test"))] == ["not_readable"]


@needs_pig_tables
@needs_tools
def test_an_entry_of_another_format_is_listed_and_not_offered(released) -> None:
    """A graph of a format this version does not read is never fetched by name; ``graphs`` lists it as such."""
    other = dataclasses.replace(released.entry, graph_format=GRAPH_FORMAT_VERSION + 1)
    listed = catalogue.Catalogue((other,), "test")
    assert listed.find(PIG) is None
    with pytest.raises(UnknownReleaseError, match="of format .* it does not read"):
        catalogue.released_graph("pig", listed=listed)
    assert [row["state"] for row in catalogue.states(listed=listed)] == ["not_readable"]


@needs_pig_tables
@needs_tools
def test_a_graph_built_here_is_named_by_organism_where_the_catalogue_lists_none(released, real_world) -> None:
    """Without a released graph of the organism, its name means the graph ``idtrack build`` wrote for its window.

    ``idtrack graphs`` lists that graph with the format and the digest its record states. Fails if a graph of the
    repository that is no catalogue entry's is listed without its format.
    """
    listed = catalogue.Catalogue((), "test")
    world = real_world(PIG)
    built = idtrack.API.graph_path(PIG, SNAPSHOT, world.repository)
    assert catalogue.resolve("pig", world.repository, listed=listed) == built
    assert catalogue.resolve(f"pig@{SNAPSHOT}", world.repository, listed=listed) == built
    rows = catalogue.states(world.repository, listed=listed)
    assert [(row["state"], row["file"]) for row in rows] == [("not_listed", built)]
    assert (rows[0]["graph_format"], rows[0]["digest"]) == (GRAPH_FORMAT_VERSION, world.api.describe().content_digest)


@needs_pig_tables
@needs_tools
def test_the_api_fetches_and_loads(released) -> None:
    """``API.fetch`` is the fetch and the load in one call."""
    api = idtrack.API.fetch("pig", source=str(released.mirror))
    assert api.graph.record.content_digest == released.entry.digest
    assert api.provenance().graph_digest == released.entry.digest


@needs_pig_tables
@needs_tools
def test_the_tool_writes_the_catalogue_and_checks_a_mirror(released, tmp_path, capsys) -> None:
    """``make_catalogue.py write`` and ``check``.

    ``write`` keeps the address of a graph that did not change; ``check`` fetches every graph and fails on a wrong one.
    """
    tool = load_tool("make_catalogue")
    out, sums = tmp_path / "written.json", tmp_path / "SHA256SUMS"
    argv = [
        "write",
        str(released.mirror),
        "--address-base",
        "https://example.org/v1",
        "--out",
        str(out),
        "--previous",
        released.listed.path,
        "--sums",
        str(sums),
    ]
    assert tool.main(argv) == 0
    (written,) = catalogue.read_catalogue(str(out)).graphs
    assert written == released.entry  # unchanged digest: the address of the previous catalogue
    assert sums.read_text() == f"{released.entry.sha256}  {released.entry.file}\n"
    argv[6:8] = ["--previous", str(tmp_path / "none.json")]
    assert tool.main(argv) == 0
    assert catalogue.read_catalogue(str(out)).graphs[0].addresses == (f"https://example.org/v1/{released.entry.file}",)
    capsys.readouterr()
    assert tool.main(["check", str(released.mirror), "--catalogue", released.listed.path]) == 0
    assert capsys.readouterr().out.endswith("every graph is right\n")
    wrong = tmp_path / "wrong.json"
    catalogue.write_catalogue(str(wrong), [dataclasses.replace(released.entry, digest="2" * 64)])
    assert tool.main(["check", str(released.mirror), "--catalogue", str(wrong)]) == 1
    assert "WRONG" in capsys.readouterr().out
    later = tmp_path / "later.json"
    catalogue.write_catalogue(str(later), [dataclasses.replace(released.entry, graph_format=GRAPH_FORMAT_VERSION + 1)])
    assert tool.main(["check", str(released.mirror), "--catalogue", str(later)]) == 1


@needs_tools
def test_the_tool_refuses_a_file_whose_name_is_not_its_graphs(real_world, tmp_path) -> None:
    """A graph file renamed is not written into a catalogue under the wrong name."""
    if not tables_path(PIG).is_file():
        pytest.skip("the cut pig tables are not available")
    built = Path(idtrack.API.graph_path(PIG, SNAPSHOT, real_world(PIG).repository))
    renamed = tmp_path / built.name.replace(f"max{SNAPSHOT}", f"max{SNAPSHOT - 1}")
    shutil.copyfile(built, renamed)
    with pytest.raises(SystemExit, match="the graph's file name is"):
        load_tool("make_catalogue").entry_of(str(renamed), ("https://example.org/x",))


@pytest.mark.usefixtures("released")
@needs_pig_tables
@needs_tools
def test_the_tools_check_takes_a_graph_a_mirror_folder_lacks_from_its_address(released, http_mirror, tmp_path) -> None:
    """A graph kept from an earlier release is not among the new assets: ``check`` fetches it from its address."""
    tool = load_tool("make_catalogue")
    kept = dataclasses.replace(released.entry, addresses=(f"{http_mirror}/{released.entry.file}",))
    path = tmp_path / "kept.json"
    catalogue.write_catalogue(str(path), [kept])
    empty = tmp_path / "new_assets"
    empty.mkdir()
    assert tool.main(["check", str(empty), "--catalogue", str(path)]) == 0
    assert tool.main(["check", "--catalogue", str(path)]) == 0

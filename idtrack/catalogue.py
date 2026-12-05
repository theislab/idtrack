"""Graphs by name: the catalogue of released graphs, the names a graph is given by, and fetching a released graph.

A graph is named, in every command and function that takes one, by any of:

- a **file path** (``idtrack_cache/graph_homo_sapiens_assembly38_min48_max116.npz``);
- an **organism** (``human``, ``homo_sapiens``): the released graph of the newest snapshot release the catalogue lists
  for it;
- an **organism at a release** (``human@116``);
- a **content digest**, its first :py:data:`DIGEST_PREFIX_LENGTH` characters or more (``0c48a186f46a``).

A name is resolved in the **repository**, the folder of graph files (the argument ``repository``; else the
environment variable :py:data:`REPOSITORY_VARIABLE`; else :py:data:`DEFAULT_REPOSITORY`). Resolving never touches the
network: a released graph that is not in the repository is an error that names the one command that fetches it. Only
:py:func:`fetch` (``idtrack fetch``, :py:meth:`idtrack.API.fetch`) uses the network.

**The catalogue** (:py:data:`CATALOGUE_FILE`, ``idtrack/default_config/released_graphs.json``, written by the
maintainers' tool ``tools/make_catalogue.py`` from the graph files themselves) ships with the package: one entry per
released graph (:py:class:`ReleasedGraph`), with its content digest and the addresses it can be fetched from. A fetched
file is accepted only when the content digest computed from its content equals the catalogue's: the digest, not the
address, says which graph a file holds, so any mirror serves (``source``), and a file whose bytes differ from the
published file's (a rebuild of the same graph records another build date) is the same graph when its content is.

Only the entries of the graph format this version reads (:py:data:`idtrack.graph.record.GRAPH_FORMAT_VERSION`) are offered;
an entry of another format is listed by :py:func:`states` as not readable by this version.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from idtrack import _arguments, _atomic, organisms
from idtrack.errors import (
    GraphFileError,
    GraphMismatchError,
    IntegrityError,
    InvalidArgumentError,
    UnknownReleaseError,
)
from idtrack.graph import GRAPH_FORMAT_VERSION, files

#: The catalogue that ships with the package (written by ``tools/make_catalogue.py``; never edited by hand).
CATALOGUE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "default_config", "released_graphs.json")

#: The version of the catalogue's layout (its key ``catalogue_format``); a catalogue of another layout is refused.
CATALOGUE_FORMAT = 1

#: The environment variable that names the repository when no ``repository`` is given.
REPOSITORY_VARIABLE = "IDTRACK_REPOSITORY"

#: The repository when neither ``repository`` nor :py:data:`REPOSITORY_VARIABLE` names one (relative to the working
#: folder; the default of ``idtrack build`` since 0.1.0).
DEFAULT_REPOSITORY = "idtrack_cache"

#: The shortest start of a content digest accepted as the name of a graph: 12 hexadecimal characters are 48 bits, so
#: two graphs that share them by chance are not to be expected among any number of graphs a project holds.
DIGEST_PREFIX_LENGTH = 12

#: Seconds to wait for a connection and for each part of an answer while downloading (requests' ``timeout``).
DOWNLOAD_TIMEOUT: tuple[float, float] = (15.0, 60.0)

#: The states of a catalogue entry or repository file in :py:func:`states`: state to meaning.
STATES: dict[str, str] = {
    "present": "The repository holds the released graph: its file records the catalogue's content digest.",
    "absent": "The repository does not hold the released graph (``idtrack fetch`` fetches it).",
    "other_graph": (
        "The repository holds a file under the released graph's name that records another content digest: another "
        "graph (a build of one's own), which a name of the released graph does not open."
    ),
    "not_readable": "The catalogue lists the graph in another graph format than this version of IDTrack reads.",
    "not_listed": (
        "A graph file of the repository that is no entry of the catalogue (its record states no entry's digest): a "
        "graph built with ``idtrack build``, or another graph under a released graph's name."
    ),
}

_HEX = re.compile(r"^[0-9a-f]+$")
_NAME = re.compile(r"^(?P<organism>[^@]+?)(?:@(?P<release>[0-9]+))?$")


@dataclass(frozen=True)
class ReleasedGraph:
    """One released graph of the catalogue.

    Attributes:
        organism (str): The organism (Ensembl's production name).
        assembly (int): The graph's primary assembly (key of the organism table).
        first_release (int): The graph's first release.
        snapshot_release (int): The graph's last release.
        graph_format (int): The graph file's format version.
        digest (str): The content digest of the graph (64 hexadecimal characters): what a fetched file must give.
        file (str): The file's name, as in a repository and among the release's assets.
        size (int): The published file's size in bytes.
        sha256 (str): The sha256 of the published file's bytes (a rebuild of the same graph has other bytes and the same
            content digest).
        built_by (str): The IDTrack version that built the graph.
        built_commit (str | None): The git commit of IDTrack that built it, where it was known.
        addresses (tuple[str, ...]): The addresses the file can be fetched from, tried in order.
    """

    organism: str
    assembly: int
    first_release: int
    snapshot_release: int
    graph_format: int
    digest: str
    file: str
    size: int
    sha256: str
    built_by: str
    built_commit: str | None
    addresses: tuple[str, ...]

    def __post_init__(self) -> None:
        """Check the entry's form: a damaged catalogue is refused, never half read."""
        problems = []
        if self.organism not in organisms.ORGANISM_TABLE:
            problems.append(f"organism {self.organism!r} is not in the organism table")
        if not (isinstance(self.digest, str) and len(self.digest) == 64 and _HEX.match(self.digest)):
            problems.append(f"digest {self.digest!r} is not 64 hexadecimal characters")
        if not (isinstance(self.sha256, str) and len(self.sha256) == 64 and _HEX.match(self.sha256)):
            problems.append(f"sha256 {self.sha256!r} is not 64 hexadecimal characters")
        match = files.GRAPH_FILE_NAME.match(self.file) if isinstance(self.file, str) else None
        if match is None:
            problems.append(f"file {self.file!r} is not the name of a graph file")
        elif (
            match.group("organism") != self.organism
            or int(match.group("assembly")) != self.assembly
            or match.group("first_release") != str(self.first_release)
            or match.group("snapshot_release") != str(self.snapshot_release)
        ):
            problems.append(f"file {self.file!r} names another graph than the entry's fields")
        for name in ("assembly", "first_release", "snapshot_release", "graph_format", "size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                problems.append(f"{name} {value!r} is not a whole number")
        if not self.addresses or not all(isinstance(a, str) and a for a in self.addresses):
            problems.append("it names no address")
        if problems:
            raise IntegrityError(f"A catalogue entry is damaged ({self.file!r}): {'; '.join(problems)}.")

    @property
    def name(self) -> str:
        """The graph's name by organism and release, ``homo_sapiens@116``."""
        return f"{self.organism}@{self.snapshot_release}"

    @property
    def readable(self) -> bool:
        """``True`` when this version of IDTrack reads the graph's format."""
        return self.graph_format == GRAPH_FORMAT_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return the entry as JSON data, in the order of its fields."""
        document = dataclasses.asdict(self)
        document["addresses"] = list(self.addresses)
        return document

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReleasedGraph:
        """Read an entry written by :py:meth:`to_dict`.

        Raises:
            idtrack.errors.IntegrityError: If a field is missing or extra, or the entry's form is damaged.
        """
        names = [f.name for f in dataclasses.fields(cls)]
        if not isinstance(data, Mapping) or sorted(data) != sorted(names):
            keys = sorted(data) if isinstance(data, Mapping) else type(data).__name__
            raise IntegrityError(f"A catalogue entry must have the keys {names}, got {keys}.")
        values = dict(data)
        values["addresses"] = tuple(values["addresses"] or ())
        return cls(**values)


@dataclass(frozen=True)
class Catalogue:
    """The released graphs a catalogue file lists.

    Attributes:
        graphs (tuple[ReleasedGraph, ...]): The entries, by organism and snapshot release.
        path (str): The file it was read from.
    """

    graphs: tuple[ReleasedGraph, ...]
    path: str

    def readable(self) -> tuple[ReleasedGraph, ...]:
        """Return the entries of the format this version reads."""
        return tuple(entry for entry in self.graphs if entry.readable)

    def find(self, organism: str, release: int | None = None) -> ReleasedGraph | None:
        """Return the readable entry of an organism at a snapshot release (``None``: its newest), or ``None``."""
        listed = [e for e in self.readable() if e.organism == organism]
        if release is not None:
            listed = [e for e in listed if e.snapshot_release == release]
        return max(listed, key=lambda e: e.snapshot_release) if listed else None

    def with_digest(self, prefix: str) -> tuple[ReleasedGraph, ...]:
        """Return the readable entries whose content digest starts with *prefix*."""
        return tuple(e for e in self.readable() if e.digest.startswith(prefix))


@dataclass(frozen=True)
class Fetched:
    """What :py:func:`fetch` did.

    Attributes:
        path (str): The graph file in the repository.
        entry (ReleasedGraph): The catalogue's entry.
        address (str | None): Where the file came from; ``None`` when the repository held it already.
        identical_bytes (bool): The file's sha256 is the published file's (else it is another file of the same
            content: a rebuild).
        seconds (float): The time the fetch took, the digest's check included.
        failures (tuple[str, ...]): The addresses tried before, each with what went wrong.
    """

    path: str
    entry: ReleasedGraph
    address: str | None
    identical_bytes: bool
    seconds: float
    failures: tuple[str, ...] = ()


def read_catalogue(path: str) -> Catalogue:
    """Read a catalogue file, checked whole.

    Args:
        path: A file written by ``tools/make_catalogue.py``.

    Returns:
        Catalogue: Its entries.

    Raises:
        idtrack.errors.IntegrityError: If the file is not a catalogue of :py:data:`CATALOGUE_FORMAT`, an entry is
            damaged, or two entries name one file or one digest.
    """
    with open(path, encoding="utf-8") as handle:
        try:
            document = json.load(handle)
        except json.JSONDecodeError as error:
            raise IntegrityError(f"The catalogue `{path}` is not JSON: {error}.") from error
    if not isinstance(document, dict) or document.get("catalogue_format") != CATALOGUE_FORMAT:
        found = document.get("catalogue_format") if isinstance(document, dict) else None
        raise IntegrityError(
            f"The catalogue `{path}` has the layout {found!r}; this version of IDTrack reads {CATALOGUE_FORMAT}."
        )
    entries = tuple(ReleasedGraph.from_dict(item) for item in document.get("graphs") or ())
    for key in ("file", "digest"):
        values = [getattr(e, key) for e in entries]
        repeated = sorted({v for v in values if values.count(v) > 1})
        if repeated:
            raise IntegrityError(f"The catalogue `{path}` lists one {key} twice: {repeated}.")
    return Catalogue(tuple(sorted(entries, key=lambda e: (e.organism, e.snapshot_release, e.first_release))), path)


@functools.cache
def _shipped() -> Catalogue:
    return read_catalogue(CATALOGUE_FILE)


def catalogue() -> Catalogue:
    """Return the catalogue that ships with this version of IDTrack (:py:data:`CATALOGUE_FILE`).

    Returns:
        Catalogue: Its entries.
    """
    return _shipped()


def write_catalogue(path: str, entries: Iterable[ReleasedGraph]) -> None:
    """Write a catalogue file (``tools/make_catalogue.py``), entries by organism and release, without showing a part.

    Args:
        path: The file.
        entries: The entries.

    Raises:
        idtrack.errors.IntegrityError: If two entries name one file or one digest (nothing is written).
    """
    listed = sorted(entries, key=lambda e: (e.organism, e.snapshot_release, e.first_release))
    document = {
        "catalogue_format": CATALOGUE_FORMAT,
        "about": (
            "The graphs this version of IDTrack fetches by name (`idtrack fetch`). Written by tools/make_catalogue.py "
            "from the graph files; a fetched file is accepted when the content digest computed from it is the "
            "entry's digest."
        ),
        "graphs": [entry.to_dict() for entry in listed],
    }
    for key in ("file", "digest"):
        values = [getattr(e, key) for e in listed]
        repeated = sorted({v for v in values if values.count(v) > 1})
        if repeated:
            raise IntegrityError(f"A catalogue cannot list one {key} twice: {repeated}.")
    _atomic.write_text(path, json.dumps(document, indent=4, allow_nan=False) + "\n")


def repository(path: str | None = None) -> str:
    """Return the repository: *path*, else the environment variable :py:data:`REPOSITORY_VARIABLE`, else the default.

    Args:
        path: A folder, or ``None``.

    Returns:
        str: The folder (it need not exist).

    Raises:
        idtrack.errors.ArgumentTypeError: If *path* is neither ``None``, a string nor a path-like object.
    """
    if path is not None:
        return _arguments.path(path, "repository")
    return os.environ.get(REPOSITORY_VARIABLE) or DEFAULT_REPOSITORY


def computed_digest(path: str) -> str:
    """Return the content digest computed from a graph file's content (not the digest its record states).

    Loads the graph (seconds; human: about 7 s and 2.0 GB of memory) and digests its content as the build does.

    Args:
        path: A graph file of the format this version reads.

    Returns:
        str: The digest.

    Raises:
        idtrack.errors.GraphFileError: If the file cannot be read as a graph file of this format.
    """
    from idtrack.build.builder import _content_digest
    from idtrack.graph.graph import TheGraph

    graph = TheGraph.load(path)
    record = graph.record
    return _content_digest(graph._frozen(), record.identifier_schemes if record is not None else {})


def _recorded(path: str) -> str | None:
    """Return the digest a graph file's record states (reads the record alone), or ``None`` if it cannot be read."""
    return files.content_digest(path)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_name(name: str) -> tuple[str, Any]:
    """Tell which form of name a string is: ``("path", path)``, ``("digest", prefix)`` or ``("organism", (o, r))``.

    A string is a path when a file or folder of that name exists, or it ends in ``.npz``, or it holds a path
    separator; a digest when it is :py:data:`DIGEST_PREFIX_LENGTH` to 64 lower-case hexadecimal characters; else an
    organism (:py:func:`idtrack.organisms.resolve_organism`) with an optional ``@<release>``.

    Args:
        name: The name.

    Returns:
        tuple[str, Any]: The form and its value (for an organism, the organism and the release or ``None``).

    Raises:
        idtrack.errors.ArgumentTypeError: If *name* is not a string.
        idtrack.errors.InvalidArgumentError: If the string is none of these forms.
        idtrack.errors.UnknownOrganismError: If it names no organism of the table.
    """
    name = _arguments.string(name, "graph").strip()
    if os.path.exists(name) or name.endswith(".npz") or os.sep in name or "/" in name:
        return "path", name
    if DIGEST_PREFIX_LENGTH <= len(name) <= 64 and _HEX.match(name):
        return "digest", name
    match = _NAME.match(name)
    if match is None or not match.group("organism").strip():
        raise InvalidArgumentError(
            f"{name!r} names no graph: give a graph file, an organism (human, homo_sapiens, ...) with an optional "
            f"@<release>, or the first {DIGEST_PREFIX_LENGTH} or more characters of a content digest.",
            argument="graph",
            value=name,
        )
    release = match.group("release")
    return "organism", (organisms.resolve_organism(match.group("organism")), None if release is None else int(release))


def _fetch_hint(entry: ReleasedGraph, folder: str) -> str:
    words = ["idtrack", "fetch", entry.name]
    return shlex.join(words if folder == repository() else [*words, "-r", folder])


def _released_file(entry: ReleasedGraph, folder: str) -> str:
    """Return the released graph's file in a repository, checked by the digest its record states."""
    path = os.path.join(folder, entry.file)
    if not os.path.isfile(path):
        raise GraphFileError(
            f"The repository `{folder}` does not hold the graph {entry.name} (content digest {entry.digest[:12]}); "
            f"fetch it with `{_fetch_hint(entry, folder)}`.",
            path,
        )
    recorded = _recorded(path)
    if recorded != entry.digest:
        raise GraphMismatchError(
            f"The file `{path}` has the name of the released graph {entry.name} but records the content digest "
            f"{recorded or 'of no graph of this format'}, not the released graph's {entry.digest}: it is another "
            "graph. Open it by its path, or fetch the released graph into another repository.",
            path,
        )
    return path


def resolve(name: str, repository_path: str | None = None, *, listed: Catalogue | None = None) -> str:
    """Return the graph file a name means, in the repository; never uses the network.

    - a path: itself (loading it says whether it is a graph file);
    - ``<organism>`` or ``<organism>@<release>``: the released graph of the catalogue (the newest snapshot for an
      organism alone), which the repository must hold under its file name with the catalogue's digest in its record;
      where the catalogue lists no graph of the organism (at that release), the graph ``idtrack build`` writes for the
      organism's whole window (:py:meth:`idtrack.API.graph_path`), the newest snapshot the repository holds for an
      organism alone;
    - a digest: the graph of the catalogue or of the repository whose content digest starts with it (one graph).

    Args:
        name: The name of a graph.
        repository_path: The repository (:py:func:`repository`).
        listed: The catalogue; ``None`` for the one that ships with the package.

    Returns:
        str: The path of the graph file.

    Raises:
        idtrack.errors.GraphFileError: If the repository does not hold the graph (the message names the command that
            fetches or builds it).
        idtrack.errors.GraphMismatchError: If the repository holds another graph under the released graph's name.
        idtrack.errors.ArgumentTypeError: If *name* is not a string, or *repository_path* not a path.
        idtrack.errors.InvalidArgumentError: If the name is none of the forms, or a digest's start fits several graphs.
        idtrack.errors.UnknownOrganismError: If it names no organism of the table.
    """
    kind, value = parse_name(name)
    if kind == "path":
        return value
    folder = repository(repository_path)
    listed = catalogue() if listed is None else listed
    if kind == "digest":
        return _by_digest(value, folder, listed)
    organism, release = value
    entry = listed.find(organism, release)
    if entry is not None:
        return _released_file(entry, folder)
    if release is not None:
        assembly = organisms.primary_assembly(organism, release)
        path = files.graph_file_path(folder, organism, assembly, organisms.first_release(organism), release)
        if os.path.isfile(path):
            return path
        raise GraphFileError(
            f"This version of IDTrack lists no released graph of {organism} at {release} "
            f"({_listed_releases(listed, organism)}), and the repository `{folder}` holds none: build it with "
            f"`idtrack build {organism} {release}{'' if folder == repository() else f' -r {folder}'}`.",
            path,
        )
    built = [
        f
        for f in files.list_graph_files(folder, organism)
        if f["first_release"] == organisms.first_release(organism)
        and f["snapshot_release"] is not None
        and not (f["session_details"] or f["forms"] or f["all_external"])
    ]
    if built:
        return max(built, key=lambda f: f["snapshot_release"])["path"]
    raise GraphFileError(
        f"This version of IDTrack lists no released graph of {organism} ({_listed_releases(listed, organism)}), "
        f"and the repository `{folder}` holds none: build one with `idtrack build {organism} <release>`.",
        folder,
    )


def _listed_releases(listed: Catalogue, organism: str) -> str:
    releases = [e.snapshot_release for e in listed.readable() if e.organism == organism]
    other = [e for e in listed.graphs if e.organism == organism and not e.readable]
    words = (
        f"it lists {organism} at {', '.join(map(str, releases))}" if releases else f"it lists no graph of {organism}"
    )
    if other:
        words += f"; {len(other)} of format {', '.join(sorted({str(e.graph_format) for e in other}))} it does not read"
    return words


def _by_digest(prefix: str, folder: str, listed: Catalogue) -> str:
    """Return the one graph whose content digest starts with *prefix*: of the catalogue, or of the repository."""
    entries = listed.with_digest(prefix)
    local = {
        f["path"]: digest
        for f in files.list_graph_files(folder)
        if (digest := _recorded(f["path"])) is not None and digest.startswith(prefix)
    }
    digests = sorted({e.digest for e in entries} | set(local.values()))
    if len(digests) > 1:
        raise InvalidArgumentError(
            f"The digest start {prefix!r} fits several graphs ({', '.join(d[:16] for d in digests)}); give more of it.",
            argument="graph",
            value=prefix,
        )
    if entries:
        return _released_file(entries[0], folder)
    if local:
        return sorted(local)[0]
    raise GraphFileError(
        f"No graph of the catalogue or of the repository `{folder}` has a content digest that starts with {prefix!r}.",
        folder,
    )


def released_graph(
    organism: str | None = None,
    release: int | None = None,
    *,
    digest: str | None = None,
    listed: Catalogue | None = None,
) -> ReleasedGraph:
    """Return the catalogue's entry of an organism (at a snapshot release; else its newest), or of a digest.

    Args:
        organism: The organism (any name :py:func:`idtrack.organisms.resolve_organism` reads), or ``None`` with
            *digest*.
        release: The snapshot release; ``None``: the newest the catalogue lists for the organism.
        digest: The content digest, or its first :py:data:`DIGEST_PREFIX_LENGTH` characters or more.
        listed: The catalogue; ``None`` for the one that ships with the package.

    Returns:
        ReleasedGraph: The entry.

    Raises:
        idtrack.errors.InvalidArgumentError: Without an organism or a digest, with both, or for a digest that fits no
            entry or several.
        idtrack.errors.ArgumentTypeError: If *organism* or *digest* is not a string, or *release* not an integer.
        idtrack.errors.UnknownOrganismError: If *organism* names no organism of the table.
        idtrack.errors.UnknownReleaseError: If the catalogue lists no graph of the organism (at the release).
    """
    listed = catalogue() if listed is None else listed
    if (organism is None) == (digest is None):
        raise InvalidArgumentError(
            "Name a released graph by its organism (and release) or by its digest, not both and not neither.",
            argument="organism",
            value=organism,
        )
    if digest is not None:
        prefix = _arguments.string(digest, "digest").strip().lower()
        found = listed.with_digest(prefix) if len(prefix) >= DIGEST_PREFIX_LENGTH and _HEX.match(prefix) else ()
        if len(found) != 1:
            what = "no released graph" if not found else "several released graphs"
            raise InvalidArgumentError(
                f"The digest {digest!r} fits {what} of this version's catalogue (give at least "
                f"{DIGEST_PREFIX_LENGTH} characters of a digest `idtrack graphs` lists).",
                argument="digest",
                value=digest,
            )
        return found[0]
    resolved = organisms.resolve_organism(_arguments.string(organism, "organism"))
    wanted = None if release is None else _arguments.release(release, "release")
    entry = listed.find(resolved, wanted)
    if entry is None:
        releases = sorted(e.snapshot_release for e in listed.readable() if e.organism == resolved)
        raise UnknownReleaseError(
            f"This version of IDTrack lists no released graph of {resolved}"
            f"{'' if wanted is None else f' at {wanted}'} ({_listed_releases(listed, resolved)}); "
            f"`idtrack build {resolved} <release>` builds one from Ensembl's tables.",
            argument="release",
            value=wanted,
            allowed=releases,
        )
    return entry


def _address(entry: ReleasedGraph, source: str) -> str:
    """Return where a mirror holds the entry's file.

    A folder or a ``file://`` address joined with the file name, an address of a folder, or the address of the file.
    """
    source = _arguments.string(source, "source").strip()
    source = source.removeprefix("file://")
    if source.endswith(entry.file):
        return source
    if "://" in source:
        return source.rstrip("/") + "/" + entry.file
    return os.path.join(source, entry.file)


def _copy(address: str, target: str, progress: bool) -> None:
    """Copy *address* (a URL or a file) into *target*."""
    if "://" not in address:
        if not os.path.isfile(address):
            raise FileNotFoundError(f"no file {address}")
        shutil.copyfile(address, target)
        return
    import requests

    from idtrack import __version__

    headers = {"User-Agent": f"idtrack/{__version__}"}
    with requests.get(address, stream=True, timeout=DOWNLOAD_TIMEOUT, headers=headers) as answer:
        answer.raise_for_status()
        total = int(answer.headers.get("Content-Length") or 0) or None
        bar = None
        if progress:
            from tqdm import tqdm

            bar = tqdm(total=total, unit="B", unit_scale=True, mininterval=0.5, ncols=100, leave=False)
        try:
            with open(target, "wb") as handle:
                for block in answer.iter_content(chunk_size=1 << 20):
                    handle.write(block)
                    if bar is not None:
                        bar.update(len(block))
        finally:
            if bar is not None:
                bar.close()


def fetch(
    entry: ReleasedGraph, repository_path: str | None = None, source: str | None = None, *, progress: bool = False
) -> Fetched:
    """Fetch a released graph into the repository; the content digest decides whether the file is the graph.

    The file is written under a temporary name in the repository, its content digest is computed
    (:py:func:`computed_digest`) and, only when it is the catalogue's, the file is renamed to its name; a file that
    gives another digest is removed and the next address is tried. A repository that holds the graph already
    (checked by computing its digest) is left as it is; a file of another graph under the released graph's name is
    never replaced.

    Args:
        entry: The catalogue's entry (:py:func:`released_graph`).
        repository_path: The repository; made if missing (:py:func:`repository`).
        source: A mirror (a folder, a ``file://`` address or an ``https://`` address of a folder or of the file) to
            fetch from instead of the catalogue's addresses.
        progress: Show the download's progress on the console.

    Returns:
        Fetched: Where the graph is, and where it came from.

    Raises:
        idtrack.errors.GraphMismatchError: If the repository holds another graph under the released graph's name, or
            every address served a file of another content digest.
        idtrack.errors.GraphFileError: If no address served the file (each failure is named).
    """
    started = time.monotonic()
    folder = repository(repository_path)
    os.makedirs(folder, exist_ok=True)
    target = os.path.join(folder, entry.file)
    if os.path.isfile(target):
        computed = computed_digest(target)
        if computed != entry.digest:
            raise GraphMismatchError(
                f"The repository `{folder}` holds a file under the name of the released graph {entry.name} whose "
                f"content gives the digest {computed}, not {entry.digest}: another graph, which is not replaced. "
                "Move it away, or fetch into another repository.",
                target,
            )
        return Fetched(target, entry, None, _sha256(target) == entry.sha256, time.monotonic() - started)
    addresses = (_address(entry, source),) if source is not None else entry.addresses
    failures: list[str] = []
    mismatched = False
    for address in addresses:
        try:
            with _atomic.replacing(target) as temporary:
                _copy(address, temporary, progress)
                computed = computed_digest(temporary)
                if computed != entry.digest:
                    mismatched = True
                    raise _Refused(f"its content gives the digest {computed}, not {entry.digest}")
                identical = _sha256(temporary) == entry.sha256
        except _Refused as refused:
            failures.append(f"{address}: {refused}")
            continue
        except GraphFileError as error:
            failures.append(f"{address}: not a graph file of this format ({error})")
            continue
        except Exception as error:  # noqa: BLE001 - any failure of one address: the next one is tried
            failures.append(f"{address}: {type(error).__name__}: {error}")
            continue
        return Fetched(target, entry, address, identical, time.monotonic() - started, tuple(failures))
    error_class = GraphMismatchError if mismatched else GraphFileError
    raise error_class(
        f"The graph {entry.name} (content digest {entry.digest}) could not be fetched: " + "; ".join(failures) + ".",
        target,
    )


class _Refused(Exception):
    """A file that an address served and that is not the graph asked for."""


def states(repository_path: str | None = None, listed: Catalogue | None = None) -> list[dict[str, Any]]:
    """Return what the catalogue lists and what the repository holds, one row per graph (``idtrack graphs``).

    The repository's files are judged by the digest their records state (fast); ``idtrack verify`` recomputes it. A
    file counts as an entry's only where it lies under the entry's name and its digest is the entry's; every other graph
    file of the repository is listed as the repository's own (``not_listed``), whatever its name, beside the entry.

    Args:
        repository_path: The repository (:py:func:`repository`).
        listed: The catalogue; ``None`` for the one that ships with the package.

    Returns:
        list[dict]: Per catalogue entry, then per graph file of the repository that is no entry's: ``name``,
        ``organism``, ``first_release``, ``snapshot_release``, ``graph_format`` (the entry's, or the format the file's
        record states; ``None`` where it states none), ``digest``, ``size``, ``state`` (a key of :py:data:`STATES`)
        and ``file`` (its path in the repository).
    """
    folder = repository(repository_path)
    listed = catalogue() if listed is None else listed
    rows = []
    entries_files = set()
    for entry in listed.graphs:
        path = os.path.join(folder, entry.file)
        recorded = _recorded(path) if os.path.isfile(path) else None
        if recorded == entry.digest:
            entries_files.add(os.path.abspath(path))
        if not entry.readable:
            state = "not_readable"
        elif not os.path.isfile(path):
            state = "absent"
        else:
            state = "present" if recorded == entry.digest else "other_graph"
        rows.append(
            {
                "name": entry.name,
                "organism": entry.organism,
                "first_release": entry.first_release,
                "snapshot_release": entry.snapshot_release,
                "graph_format": entry.graph_format,
                "digest": entry.digest,
                "size": entry.size,
                "state": state,
                "file": path,
            }
        )
    for found in files.list_graph_files(folder):
        if os.path.abspath(found["path"]) in entries_files:
            continue
        digest, graph_format = files.recorded_identity(found["path"])
        rows.append(
            {
                "name": os.path.basename(found["path"]),
                "organism": found["organism"],
                "first_release": found["first_release"],
                "snapshot_release": found["snapshot_release"],
                "graph_format": graph_format,
                "digest": digest,
                "size": os.path.getsize(found["path"]),
                "state": "not_listed",
                "file": found["path"],
            }
        )
    return rows


__all__ = [
    "CATALOGUE_FILE",
    "CATALOGUE_FORMAT",
    "DEFAULT_REPOSITORY",
    "DIGEST_PREFIX_LENGTH",
    "DOWNLOAD_TIMEOUT",
    "REPOSITORY_VARIABLE",
    "STATES",
    "Catalogue",
    "Fetched",
    "ReleasedGraph",
    "catalogue",
    "computed_digest",
    "fetch",
    "parse_name",
    "read_catalogue",
    "released_graph",
    "repository",
    "resolve",
    "states",
    "write_catalogue",
]

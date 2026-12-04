#!/usr/bin/env python3
"""Measure what building, fetching, loading and converting cost, and write the tables the page of time and memory shows.

Usage (from the root of the repository, with the package importable)::

    python tools/measure_performance.py build <organism> <snapshot release> --tables <folder> --work <folder> --out <json>
    python tools/measure_performance.py graph <graph> --out <json> [--catalogue <file>]
    python tools/measure_performance.py batch <graph> --out <json> [--names <file>]
    python tools/measure_performance.py harmonize <graph> --inputs <folder> --work <folder> --out <json>
    python tools/measure_performance.py page <folder of the json files> [--out <folder>]

Each measure writes one JSON file; ``page`` reads every file of a folder and writes the data the page includes
(``docs/performance/`` by default): ``organisms.csv``, the table of human, mouse, pig and the two macaques, one column
per organism measured; ``other.inc``, the table of the other organisms measured, or a sentence where none was; and
``values.inc``, the substitutions the page's sentences use (``|perf_batch_ids_default_s|``). Run each measure in a
process of its own on an otherwise idle machine (a batch job with the cores it asks for); every time is the wall time
of the process that measures it.

- ``build``: the two builds of a graph from Ensembl's tables (``API.build``), each in a new process: the **first
  build**, in a new repository under ``--work`` whose table folders hold only Ensembl's own tables, linked from the
  local repository ``--tables`` (the tables of a release, ``ens<release>_mysql_*``, and the index of Ensembl's files
  and the assembly mappings a build downloads), so that the build computes every table derived from them; then the
  **build with the derived tables stored** (``rebuild=True``) in the same repository. Per build the seconds and the
  peak resident memory of its process; the size of the table folders after the first (a linked table counted at the
  size of its file); the graph file's size; and whether the two builds give one content digest.
- ``graph``: on a graph file: its size; the load (:py:meth:`idtrack.API.load` in three new processes, the file read
  once before each so that it is in the operating system's cache; the lower median and the resident memory after
  it); a fetch from a mirror folder (``idtrack fetch <organism> --from <the graph's folder>`` into an empty repository,
  three new processes, the median of the seconds the command reports; ``--catalogue`` names the catalogue to read in
  place of the shipped one, before a release lists the graph); and single conversions: one call of
  :py:meth:`idtrack.API.convert` per string of a fixed sample of the graph's own identifiers (:py:func:`sample`), in
  three runs in one process, the run of the median rate kept with its median and 99th percentile of one call and its
  slowest call. The answers of the three runs must be equal; their digest is kept.
- ``batch``: :py:meth:`idtrack.API.convert_many` on two batches, each with a release given (the snapshot release) and
  without one (the default call), each call in a new process with the graph loaded first: 30,000 identifiers of the
  graph (20,000 Ensembl gene ids and 10,000 names shaped like symbols, seeded); and, with ``--names``, the first 20,000
  distinct strings of a file of names, one per line.
- ``harmonize``: :py:class:`idtrack.harmonize.HarmonizeFeatures` on three 10x Genomics datasets of human blood
  cells (their features read by id, then by symbol, each at its dataset's release
  given, to HGNC symbols at the graph's snapshot release), the constructor and the merge of the intersection timed, and
  the peak memory of the process. ``--inputs`` is a folder that holds the three matrix folders as 10x Genomics publishes
  them (:py:data:`DATASETS`; ``tools/README.md`` names where).

``tools/README.md`` says when the measures are run and on what.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import resource
import statistics
import subprocess  # noqa: S404 - each measure runs in a process of its own
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
#: The seed of the sample of single conversions.
SAMPLE_SEED = 7468
#: The number of strings drawn per kind of identifier (gene, transcript, translation ids, external identifiers).
SAMPLE_PER_KIND = 2000
#: The seed of the batch of 30,000 identifiers.
BATCH_SEED = 20261202
#: The organisms' columns of the page, in order, with their headings.
ORGANISMS = {
    "sus_scrofa": "Pig",
    "macaca_mulatta": "Rhesus",
    "macaca_fascicularis": "Cynomolgus",
    "mus_musculus": "Mouse",
    "homo_sapiens": "Human",
    "rattus_norvegicus": "Rat",
    "danio_rerio": "Zebrafish",
    "callithrix_jacchus": "Marmoset",
    "pan_troglodytes": "Chimpanzee",
    "gorilla_gorilla": "Gorilla",
    "oryctolagus_cuniculus": "Rabbit",
    "microcebus_murinus": "Mouse lemur",
}
#: The three datasets of the harmonizer's measure: name to (folder of the matrix, feature file, release given).
DATASETS = {
    "pbmc3k": ("pbmc3k/filtered_gene_bc_matrices/hg19", "genes.tsv", 75),
    "pbmc_1k_v3": ("pbmc_1k_v3/filtered_feature_bc_matrix", "features.tsv.gz", 93),
    "500_PBMC_3p_LT_Chromium_X": ("500_PBMC_3p_LT_Chromium_X/filtered_feature_bc_matrix", "features.tsv.gz", 98),
}


def rss_gb() -> float:
    """Return the resident memory of this process, in GB (from ``/proc``; ``nan`` where it does not exist)."""
    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024 / 1e9
    except OSError:
        pass
    return float("nan")


def peak_gb(who: int = resource.RUSAGE_SELF) -> float:
    """Return the peak resident memory of this process (or of its finished children), in GB."""
    return resource.getrusage(who).ru_maxrss * 1024 / 1e9


def _canonical(value: Any) -> str:
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    return json.dumps(value, sort_keys=True, default=repr)


def _child(*arguments: str) -> dict[str, Any]:
    """Run this tool's hidden subcommand in a new process and return the JSON of its last line."""
    done = subprocess.run(  # noqa: S603 - this tool
        [sys.executable, str(Path(__file__).resolve()), *arguments], capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        raise SystemExit(f"measure_performance: {' '.join(arguments[:2])} failed:\n{done.stderr[-4000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def _write(path: str, data: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1, sort_keys=True)
        handle.write("\n")


def _environment() -> dict[str, Any]:
    import platform

    from idtrack import __version__

    return {
        "idtrack": __version__,
        "python": platform.python_version(),
        "cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


# ----------------------------------------------------------------------------------------------------------------------
# build


def _is_ensembl_table(name: str) -> bool:
    """A file of a table folder that holds one of Ensembl's own tables (``ens<release>_mysql_<table>...``)."""
    return name.startswith("ens") and "_mysql_" in name


def first_build_repository(tables: Path, work: Path) -> Path:
    """Make a repository under *work* whose table folders hold only Ensembl's own tables, linked from *tables*.

    Args:
        tables: A local repository in which the organism's graph was built (it holds Ensembl's tables).
        work: A folder for the new repository; it must not hold one already.

    Returns:
        Path: The new repository.

    Raises:
        SystemExit: If *work* holds a repository already, or *tables* holds no table folder.
    """
    repository = work / "repository"
    if repository.exists():
        raise SystemExit(f"measure_performance: {repository} exists; give an empty work folder")
    folders = (
        sorted(p for p in (tables / "idtrack_tables").iterdir() if p.is_dir())
        if (tables / "idtrack_tables").is_dir()
        else []
    )
    if not folders:
        raise SystemExit(f"measure_performance: {tables} holds no table folder (idtrack_tables/)")
    for folder in folders:
        target = repository / "idtrack_tables" / folder.name
        target.mkdir(parents=True)
        for item in folder.iterdir():
            if _is_ensembl_table(item.name):
                (target / item.name).symlink_to(item.resolve())
    for item in tables.iterdir():
        if item.name.startswith("ensembl_https_index_"):
            (repository / item.name).symlink_to(item.resolve())
    chains = tables / "assembly_chain"
    if chains.is_dir():
        for path in chains.rglob("*"):
            if path.is_file():
                linked = repository / "assembly_chain" / path.relative_to(chains)
                linked.parent.mkdir(parents=True, exist_ok=True)
                linked.symlink_to(path.resolve())
    return repository


def _tables_bytes(repository: Path) -> int:
    return sum(p.stat().st_size for p in (repository / "idtrack_tables").rglob("*") if p.is_file())


def measure_build(organism: str, release: int, tables: Path, work: Path) -> dict[str, Any]:
    """Measure the first build and the build with the derived tables stored, each in a new process.

    Args:
        organism: The organism.
        release: The snapshot release.
        tables: A local repository that holds Ensembl's tables of the organism.
        work: An empty folder for the new repository.

    Returns:
        dict[str, Any]: The measure.
    """
    repository = first_build_repository(tables, work)
    first = _child("_build", organism, str(release), str(repository), "first")
    tables_bytes = _tables_bytes(repository)
    second = _child("_build", organism, str(release), str(repository), "rebuild")
    return {
        "measure": "build",
        "organism": organism,
        "snapshot_release": release,
        "first_build_s": first["seconds"],
        "first_build_peak_gb": first["peak_gb"],
        "stored_build_s": second["seconds"],
        "stored_build_peak_gb": second["peak_gb"],
        "tables_bytes": tables_bytes,
        "graph_bytes": second["graph_bytes"],
        "same_digest": first["digest"] == second["digest"],
        "digest": second["digest"],
        **_environment(),
    }


def _build_once(organism: str, release: int, repository: str, kind: str) -> dict[str, Any]:
    from idtrack import API

    started = time.perf_counter()
    api = API.build(organism, release, repository, rebuild=kind == "rebuild")
    seconds = time.perf_counter() - started
    path = API.graph_path(organism, release, repository)
    return {
        "seconds": seconds,
        "peak_gb": peak_gb(),
        "graph_bytes": os.path.getsize(path),
        "digest": api.describe().content_digest,
    }


# ----------------------------------------------------------------------------------------------------------------------
# graph: size, load, fetch, single conversions


def _load_once(graph: str) -> dict[str, Any]:
    with open(graph, "rb") as handle:  # into the operating system's cache
        while handle.read(1 << 24):
            pass
    from idtrack import API

    started = time.perf_counter()
    API.load(graph)
    return {"seconds": time.perf_counter() - started, "rss_gb": rss_gb()}


def _fetch_once(graph: str, catalogue: str | None) -> dict[str, Any]:
    from idtrack import API
    from idtrack import catalogue as listing

    if catalogue:
        listed = listing.read_catalogue(catalogue)
        listing._shipped = lambda: listed  # type: ignore[assignment] # noqa: SLF001 - a catalogue before its release
    organism = API.load(graph).describe().organism
    digest = API.load(graph).describe().content_digest
    with tempfile.TemporaryDirectory(prefix="idtrack_fetch_") as empty:
        entry = listing.released_graph(None, None, digest=digest)
        started = time.perf_counter()
        listing.fetch(entry, empty, os.path.dirname(os.path.abspath(graph)))
        seconds = time.perf_counter() - started
    return {"organism": organism, "seconds": seconds, "peak_gb": peak_gb()}


def sample(api: Any) -> list[tuple[str, int, str | None]]:
    """Return the sample of single conversions of a graph: ``(string, release read, database or None)``.

    Up to :py:data:`SAMPLE_PER_KIND` identifiers of each kind of node (Ensembl gene, transcript and translation ids,
    identifiers of the external databases), seeded (:py:data:`SAMPLE_SEED`); each read at a seeded release of one of its
    active ranges, an Ensembl id written with its version or without it, one in four converted to a seeded database
    of the snapshot release other than Ensembl's. Distinct and sorted.

    Args:
        api: An API over the graph.

    Returns:
        list[tuple[str, int, str | None]]: The sample.
    """
    graph = api.graph
    rng = random.Random(SAMPLE_SEED)  # noqa: S311 - a seeded sample, not a secret
    releases = set(api.releases())
    target = graph.snapshot_release
    kinds: dict[str, list[str]] = {
        "ensembl_gene": [],
        "ensembl_transcript": [],
        "ensembl_translation": [],
        "external": [],
    }
    for node in graph.nodes:
        kind = graph.node_type(node)
        if kind in kinds and not str(node).endswith((".Void", ".Retired")):
            kinds[kind].append(str(node))
    databases = [
        d
        for d in api.final_databases(target)
        if not d.startswith("synonym") and d not in ("ensembl_gene", "base_ensembl_gene")
    ]
    drawn: set[tuple[str, int, str | None]] = set()
    for kind, nodes in sorted(kinds.items()):
        nodes.sort()
        for node in rng.sample(nodes, min(SAMPLE_PER_KIND, len(nodes))):
            ranges = graph.active_ranges(node)
            if not ranges:
                continue
            first, last = ranges[rng.randrange(len(ranges))]
            last = min(last, target)
            release = rng.randint(int(first), int(last)) if last >= first else int(first)
            if release not in releases:
                continue
            text = node if kind == "external" or rng.random() < 0.5 else node.rsplit(".", 1)[0]
            database = rng.choice(databases) if databases and rng.random() < 0.25 else None
            drawn.add((text, release, database))
    return sorted(drawn, key=str)


def _conversions(graph: str) -> dict[str, Any]:
    from idtrack import API

    api = API.load(graph)
    strings = sample(api)
    target = api.graph.snapshot_release
    runs = []
    for _ in range(3):
        times = []
        digest = hashlib.sha256()
        started = time.perf_counter()
        for text, release, database in strings:
            began = time.perf_counter()
            try:
                answer: Any = api.convert(text, from_release=release, to_release=target, to_database=database)
            except Exception as error:  # noqa: BLE001 - an error is timed as an answer
                answer = {"error": type(error).__name__, "text": str(error)}
            times.append(time.perf_counter() - began)
            digest.update(hashlib.sha256(_canonical(answer).encode()).digest())
        runs.append((len(strings) / (time.perf_counter() - started), sorted(times), digest.hexdigest()))
    middle = sorted(runs, key=lambda run: run[0])[1]
    rate, times, digest_hex = middle
    return {
        "strings": len(strings),
        "per_second": rate,
        "median_ms": 1000 * statistics.median(times),
        "p99_ms": 1000 * times[int(0.99 * (len(times) - 1))],
        "slowest_s": times[-1],
        "rates": [run[0] for run in runs],
        "answers_digest": digest_hex,
        "same_answers": len({run[2] for run in runs}) == 1,
    }


def measure_graph(graph: str, catalogue: str | None) -> dict[str, Any]:
    """Measure a graph file: size, load and memory, a fetch from a mirror folder, single conversions.

    Args:
        graph: The graph file.
        catalogue: A catalogue that lists the graph, read in place of the shipped one; ``None``: the shipped one.

    Returns:
        dict[str, Any]: The measure.
    """
    loads = sorted((_child("_load", graph) for _ in range(3)), key=lambda run: run["seconds"])
    fetches = sorted((_child("_fetch", graph, catalogue or "") for _ in range(3)), key=lambda run: run["seconds"])
    conversions = _child("_conversions", graph)
    return {
        "measure": "graph",
        "organism": fetches[1]["organism"],
        "graph": os.path.basename(graph),
        "graph_bytes": os.path.getsize(graph),
        "load_s": loads[1]["seconds"],
        "rss_after_load_gb": loads[1]["rss_gb"],
        "loads": loads,
        "fetch_s": fetches[1]["seconds"],
        "fetch_peak_gb": max(run["peak_gb"] for run in fetches),
        "fetches": fetches,
        **conversions,
        **_environment(),
    }


# ----------------------------------------------------------------------------------------------------------------------
# batch


def batch_identifiers(api: Any) -> list[str]:
    """Return the batch of 30,000 identifiers: 20,000 Ensembl gene ids and 10,000 names shaped like symbols, seeded.

    Args:
        api: An API over the graph.

    Returns:
        list[str]: The identifiers, shuffled with the same seed.
    """
    from idtrack import ids

    graph = api.graph
    genes = sorted({ids.split(str(n))[0] for n in graph.nodes if graph.node_type(n) == "ensembl_gene"})
    names = sorted(
        str(n)
        for n in graph.nodes
        if graph.node_type(n) == ids.EXTERNAL and str(n).isupper() and str(n).isalnum() and 3 <= len(str(n)) <= 8
    )
    rng = random.Random(BATCH_SEED)  # noqa: S311 - a seeded sample, not a secret
    items = rng.sample(genes, min(20000, len(genes))) + rng.sample(names, min(10000, len(names)))
    rng.shuffle(items)
    return items


def _batch_once(graph: str, which: str, mode: str, names: str) -> dict[str, Any]:
    from idtrack import API

    api = API.load(graph)
    if which == "ids":
        items = batch_identifiers(api)
    else:
        with open(names, encoding="utf-8") as handle:
            items = list(dict.fromkeys(line.strip() for line in handle if line.strip()))[:20000]
    options = {"from_release": api.graph.snapshot_release} if mode == "given" else {}
    started = time.perf_counter()
    table = api.convert_many(items, **options)
    seconds = time.perf_counter() - started
    digest = hashlib.sha256()
    for result in table:
        digest.update(hashlib.sha256(_canonical(result).encode()).digest())
    return {"items": len(items), "seconds": seconds, "peak_gb": peak_gb(), "answers_digest": digest.hexdigest()}


def measure_batch(graph: str, names: str | None) -> dict[str, Any]:
    """Measure ``convert_many`` on the batch of identifiers and the batch of names, each call in a new process.

    Args:
        graph: The graph file.
        names: A file of names, one per line; ``None``: the batch of names is not measured.

    Returns:
        dict[str, Any]: The measure.
    """
    out: dict[str, Any] = {"measure": "batch", "graph": os.path.basename(graph)}
    for which in ("ids", "names"):
        if which == "names" and not names:
            continue
        for mode in ("given", "default"):
            out[f"{which}_{mode}"] = _child("_batch", graph, which, mode, names or "")
    if names:
        with open(names, "rb") as handle:
            out["names_sha256"] = hashlib.sha256(handle.read()).hexdigest()
    from idtrack import API

    out["organism"] = API.load(graph).describe().organism
    return {**out, **_environment()}


# ----------------------------------------------------------------------------------------------------------------------
# harmonize


def _dataset(folder: Path, features: str, by: str) -> Any:
    """Read a 10x matrix folder into an AnnData with its features named by id or by symbol (made unique as scanpy does)."""
    import collections
    import gzip

    import anndata as ad
    import pandas as pd
    import scipy.io
    import scipy.sparse as sp

    opener = gzip.open if features.endswith(".gz") else open
    with opener(folder / features, "rt") as handle:
        rows = [line.rstrip("\n").split("\t") for line in handle]
    matrix = next(p for p in folder.iterdir() if p.name.startswith("matrix.mtx"))
    counts = sp.csr_matrix(scipy.io.mmread(str(matrix)).T)
    seen: collections.Counter[str] = collections.Counter()
    names = []
    for row in rows:
        name = row[0] if by == "id" else row[1]
        names.append(name if seen[name] == 0 else f"{name}-{seen[name]}")
        seen[name] += 1
    var = pd.DataFrame({"gene_id": [r[0] for r in rows], "symbol": [r[1] for r in rows]}, index=names)
    obs = pd.DataFrame(index=[f"c{i}" for i in range(counts.shape[0])])
    return ad.AnnData(X=counts, obs=obs, var=var)


def measure_harmonize(graph: str, inputs: Path, work: Path) -> dict[str, Any]:
    """Measure the harmonizer on the three datasets of :py:data:`DATASETS` (in this process).

    Args:
        graph: The human graph file.
        inputs: The folder that holds the three matrix folders.
        work: An empty folder for the datasets written as ``.h5ad`` and the harmonizer's files.

    Returns:
        dict[str, Any]: The measure.
    """
    from idtrack import API
    from idtrack.harmonize import HarmonizeFeatures

    api = API.load(graph)
    snapshot = api.graph.snapshot_release
    out: dict[str, Any] = {"measure": "harmonize", "graph": os.path.basename(graph), "organism": "homo_sapiens"}
    for by in ("id", "symbol"):
        paths = {}
        for name, (folder, features, _) in DATASETS.items():
            path = work / f"{name}_{by}.h5ad"
            _dataset(inputs / folder, features, by).write_h5ad(path)
            paths[name] = str(path)
        started = time.perf_counter()
        harmonizer = HarmonizeFeatures(
            project_name=f"performance_{by}",
            data_h5ad_dict=paths,
            project_local_repository=str(work / f"harmonizer_{by}"),
            idtrack_local_repository=os.path.dirname(os.path.abspath(graph)),
            to_release=snapshot,
            organism="homo_sapiens",
            snapshot_release=snapshot,
            to_database="HGNC Symbol",
            from_release_by_dataset={name: release for name, (_, _, release) in DATASETS.items()},
            api=api,
            verbosity=0,
        )
        constructed = time.perf_counter() - started
        started = time.perf_counter()
        merged = harmonizer.unify_multiple_anndatas(features="intersect", merge="sum", keep_unconverted=False)
        out[by] = {
            "construct_s": constructed,
            "intersect_s": time.perf_counter() - started,
            "features": {name: int(len(_dataset(inputs / f, x, by).var)) for name, (f, x, _) in DATASETS.items()},
            "genes_in_intersection": int(merged.n_vars),
        }
    out["peak_gb"] = peak_gb()
    return {**out, **_environment()}


# ----------------------------------------------------------------------------------------------------------------------
# page


def _minutes(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d}" if minutes >= 60 else f"{max(minutes, 1)} min"


#: The rows of a table of organisms: label, and the cell of one organism's measures.
ROWS: tuple[tuple[str, Any], ...] = (
    ("First build (Ensembl's tables on disk)", lambda m: _minutes(m["first_build_s"])),
    ("Build with the derived tables stored", lambda m: _minutes(m["stored_build_s"])),
    (
        "Peak memory of the build: first / with the derived tables stored",
        lambda m: f"{m['first_build_peak_gb']:.1f} / {m['stored_build_peak_gb']:.1f} GB",
    ),
    ("Tables on disk", lambda m: f"{m['tables_bytes'] / 1e9:.2f} GB"),
    ("Graph file", lambda m: f"{m['graph_bytes'] / 1e6:.1f} MB"),
    ("Fetch from a mirror folder", lambda m: f"{m['fetch_s']:.1f} s"),
    ("Load of the graph file", lambda m: f"{m['load_s']:.2f} s"),
    ("Resident memory after the load", lambda m: f"{m['rss_after_load_gb']:.2f} GB"),
    ("Single conversions per second", lambda m: f"{m['per_second']:.0f}"),
    ("Per conversion: median / 99th percentile", lambda m: f"{m['median_ms']:.2f} / {m['p99_ms']:.1f} ms"),
    ("Slowest conversion", lambda m: f"{m['slowest_s']:.2f} s"),
)


def _organism_table(path: Path, organisms: list[str], by_organism: dict[str, dict[str, Any]]) -> None:
    """Write a table of :py:data:`ROWS`, one column per organism; a cell not measured is written ``not measured``."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        table = csv.writer(handle, quoting=csv.QUOTE_ALL, lineterminator="\n")
        table.writerow(["", *(ORGANISMS[o] for o in organisms)])
        for label, cell in ROWS:
            values = []
            for organism in organisms:
                try:
                    values.append(cell(by_organism[organism]))
                except KeyError:
                    values.append("not measured")
            table.writerow([label, *values])


def page(folder: Path, out: Path) -> None:
    """Write the data of the page from the measures of a folder.

    ``organisms.csv``: the table of the five organisms of the first columns of :py:data:`ORGANISMS` that were
    measured; ``other.inc``: the table of the other organisms measured (``organisms_other.csv``), or a sentence where
    none was; ``values.inc``: the substitutions of the page's sentences.

    Args:
        folder: The folder of the JSON files of the measures.
        out: The folder of the page's data.
    """
    measures = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
    by_organism: dict[str, dict[str, Any]] = {}
    for measure in measures:
        if measure["measure"] in ("build", "graph"):
            by_organism.setdefault(measure["organism"], {}).update(measure)
    out.mkdir(parents=True, exist_ok=True)
    first = list(ORGANISMS)[:5]
    measured = [o for o in ORGANISMS if o in by_organism]
    _organism_table(out / "organisms.csv", [o for o in measured if o in first], by_organism)
    others = [o for o in measured if o not in first]
    if others:
        _organism_table(out / "organisms_other.csv", others, by_organism)
        other = [
            ".. csv-table::",
            "    :file: organisms_other.csv",
            "    :header-rows: 1",
            "    :stub-columns: 1",
        ]
    else:
        other = [
            "None of the other organisms' graphs was measured with this version; ``tools/measure_performance.py`` "
            "measures them as it measures the five above."
        ]
    (out / "other.inc").write_text("\n".join(other) + "\n", encoding="utf-8")
    values: dict[str, str] = {}
    for measure in measures:
        if measure["measure"] == "batch":
            for key in ("ids_given", "ids_default", "names_given", "names_default"):
                if key in measure:
                    run = measure[key]
                    values[f"perf_batch_{key}_s"] = f"{run['seconds']:.1f} s"
                    values[f"perf_batch_{key}_rate"] = f"{run['items'] / run['seconds']:,.0f}"
                    values[f"perf_batch_{key}_peak"] = f"{run['peak_gb']:.1f} GB"
        if measure["measure"] == "harmonize":
            values["perf_harmonize_id_s"] = f"{measure['id']['construct_s']:.0f} s"
            values["perf_harmonize_symbol_s"] = f"{measure['symbol']['construct_s']:.0f} s"
            merges = [measure[by]["intersect_s"] for by in ("id", "symbol")]
            values["perf_harmonize_merge_s"] = f"{min(merges):.0f} to {max(merges):.0f} s"
            values["perf_harmonize_peak"] = f"{measure['peak_gb']:.1f} GB"
            features = measure["id"]["features"]
            values["perf_harmonize_features"] = ", ".join(f"{features[name]:,}" for name in DATASETS)
    versions = sorted({m.get("idtrack", "") for m in measures})
    values["perf_idtrack"] = ", ".join(versions)
    text = [".. The values the page of time and memory states, written by tools/measure_performance.py page."]
    text += [f".. |{key}| replace:: {value}" for key, value in sorted(values.items())]
    (out / "values.inc").write_text("\n".join(text) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: The arguments; ``None``: ``sys.argv[1:]``.

    Returns:
        int: The exit status.
    """
    argv = sys.argv[1:] if argv is None else argv
    hidden = {
        "_build": lambda a: _build_once(a[0], int(a[1]), a[2], a[3]),
        "_load": lambda a: _load_once(a[0]),
        "_fetch": lambda a: _fetch_once(a[0], a[1] or None),
        "_conversions": lambda a: _conversions(a[0]),
        "_batch": lambda a: _batch_once(a[0], a[1], a[2], a[3]),
    }
    if argv and argv[0] in hidden:
        print(json.dumps(hidden[argv[0]](argv[1:])))
        return 0
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="the two builds of a graph")
    build.add_argument("organism")
    build.add_argument("release", type=int)
    build.add_argument("--tables", required=True, help="a local repository that holds Ensembl's tables")
    build.add_argument("--work", required=True, help="an empty folder for the new repository")
    build.add_argument("--out", required=True)
    graph = commands.add_parser("graph", help="size, load, fetch and single conversions of a graph file")
    graph.add_argument("graph")
    graph.add_argument("--catalogue", help="a catalogue that lists the graph, in place of the shipped one")
    graph.add_argument("--out", required=True)
    batch = commands.add_parser("batch", help="convert_many on the batches")
    batch.add_argument("graph")
    batch.add_argument("--names", help="a file of names, one per line")
    batch.add_argument("--out", required=True)
    harmonize = commands.add_parser("harmonize", help="the harmonizer on three 10x datasets")
    harmonize.add_argument("graph")
    harmonize.add_argument("--inputs", required=True, help="the folder of the three matrix folders")
    harmonize.add_argument("--work", required=True, help="an empty folder")
    harmonize.add_argument("--out", required=True)
    write = commands.add_parser("page", help="write the page's data from a folder of measures")
    write.add_argument("folder")
    write.add_argument("--out", default=str(ROOT / "docs" / "performance"))
    arguments = parser.parse_args(argv)
    if arguments.command == "build":
        _write(
            arguments.out,
            measure_build(arguments.organism, arguments.release, Path(arguments.tables), Path(arguments.work)),
        )
    elif arguments.command == "graph":
        _write(arguments.out, measure_graph(arguments.graph, arguments.catalogue))
    elif arguments.command == "batch":
        _write(arguments.out, measure_batch(arguments.graph, arguments.names))
    elif arguments.command == "harmonize":
        work = Path(arguments.work)
        work.mkdir(parents=True, exist_ok=True)
        if any(work.iterdir()):
            raise SystemExit(f"measure_performance: {work} is not empty")
        _write(arguments.out, measure_harmonize(arguments.graph, Path(arguments.inputs), work))
    else:
        page(Path(arguments.folder), Path(arguments.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

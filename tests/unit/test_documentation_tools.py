"""The tools that make the documentation's outputs and numbers: ``tools/make_doc_examples.py``, ``tools/measure_performance.py``.

The examples' tool runs examples of its own form on the graph of pig built from its cut tables, named in a catalogue of
the test's own (as the tool does before a release lists its graphs); the pages' examples themselves need the whole
graphs and are run by the tool as ``tools/README.md`` says. The measures' tool draws its sample and times its
conversions on the same graph, and writes the page's data from measures given as files.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

import idtrack
from idtrack import catalogue
from tests._real_tables import SNAPSHOT, tables_path
from tests._tools import TOOLS, load_tool

PIG = "sus_scrofa"
DOCS = Path(__file__).resolve().parents[2] / "docs"
needs_pig_tables = pytest.mark.skipif(not tables_path(PIG).is_file(), reason="the cut pig tables are not available")
pytestmark = pytest.mark.skipif(
    not TOOLS.is_dir() or not DOCS.is_dir(), reason="tools/ and docs/ are not beside the tests"
)


@pytest.fixture
def pig_catalogue(real_world, tmp_path) -> tuple[str, str]:
    """The repository of the cut pig graph and a catalogue that lists it: ``(repository, catalogue file)``."""
    world = real_world(PIG)
    built = idtrack.API.graph_path(PIG, SNAPSHOT, world.repository)
    entry = load_tool("make_catalogue").entry_of(built, ("https://example.org/v0/" + os.path.basename(built),))
    path = tmp_path / "released_graphs.json"
    catalogue.write_catalogue(str(path), [entry])
    return world.repository, str(path)


def _page(folder: Path, files: dict[str, str]) -> Path:
    page = folder / "examples" / "page"
    page.mkdir(parents=True)
    for name, text in files.items():
        (page / name).write_text(text, encoding="utf-8")
    return folder / "examples"


@needs_pig_tables
def test_make_doc_examples_writes_what_the_examples_print_and_checks_it(pig_catalogue, tmp_path, capsys) -> None:
    """Python examples share their names in order, command lines run in one folder, the repository is named neutrally.

    Fails if an output is not what the example printed, if a second example does not see the first one's names, if a
    path of the machine stays in an output, or if ``--check`` does not find a changed output.
    """
    repository, listed = pig_catalogue
    tool = load_tool("make_doc_examples")
    examples = _page(
        tmp_path,
        {
            "01_fetch.py": 'from idtrack import API\n\napi = API.fetch("pig")\nprint(api.describe().organism)\n',
            "02_convert.py": "print(api.releases()[-1])\n",
            "03_command.sh": "# a comment line\nidtrack info pig | head -1\nidtrack fetch pig | head -1 | cut -f1\n",
        },
    )
    arguments = ["run", "--repository", repository, "--catalogue", listed, "--examples", str(examples)]
    assert tool.main(arguments) == 0
    page = examples / "page"
    assert (page / "01_fetch.out").read_text() == f"{PIG}\n"
    assert (page / "02_convert.out").read_text() == f"{SNAPSHOT}\n"
    transcript = (page / "03_command.out").read_text()
    assert transcript.startswith(f"$ idtrack info pig | head -1\norganism: {PIG}\n$ idtrack fetch pig")
    assert transcript.splitlines()[-1].startswith("idtrack_cache/graph_sus_scrofa_")
    assert repository not in transcript
    capsys.readouterr()
    assert tool.main([*arguments, "--check"]) == 0
    (page / "02_convert.out").write_text("114\n")
    assert tool.main([*arguments, "--check"]) == 1
    assert "page/02_convert.py: DIFFERS" in capsys.readouterr().out


@needs_pig_tables
def test_make_doc_examples_fails_a_page_whose_example_raises_and_writes_nothing_for_it(pig_catalogue, tmp_path) -> None:
    """An example that raises fails the run and leaves the page's outputs as they were; a failed command is shown.

    Fails if a raising example writes an output or the run passes, or if a command's exit status is not shown.
    """
    repository, listed = pig_catalogue
    tool = load_tool("make_doc_examples")
    examples = _page(
        tmp_path, {"01_raises.py": "raise ValueError('no')\n", "02_fails.sh": "idtrack info no_such_graph\n"}
    )
    arguments = ["run", "--repository", repository, "--catalogue", listed, "--examples", str(examples)]
    assert tool.main(arguments) == 1
    assert not list((examples / "page").glob("*.out"))
    (examples / "page" / "01_raises.py").unlink()
    assert tool.main(arguments) == 0
    transcript = (examples / "page" / "02_fails.out").read_text()
    assert transcript.splitlines()[-1] == "[exit status 1]"
    assert "idtrack: error:" in transcript


def test_the_readme_holds_the_code_and_the_output_of_the_examples_it_names() -> None:
    """``README.rst`` shows the files of each example it names, as ``tools/make_doc_examples.py`` writes them.

    Fails if the README's code or output of an example differs from the example's files (an edit by hand, or an output
    made again and not written into the README).
    """
    tool = load_tool("make_doc_examples")
    text = (DOCS.parent / "README.rst").read_text(encoding="utf-8")
    assert tool.README_MARKER.pattern and any(tool.README_MARKER.match(line) for line in text.splitlines())
    assert tool.readme_with_examples(text) == text


def test_make_doc_examples_checks_and_links_the_inputs_a_page_names(tmp_path) -> None:
    """A page that names an input of the table gets it linked; a missing or another file fails the page.

    Fails if an input is not found by its name in an example, or if a file of another sha256 is taken.
    """
    tool = load_tool("make_doc_examples")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "genes.tsv").write_text("ENSG00000141510\tTP53\n", encoding="utf-8")
    examples = _page(tmp_path, {"01_read.sh": "cut -f2 genes.tsv\n"})
    digest = tool._sha256(inputs / "genes.tsv")  # noqa: SLF001
    (examples / "inputs.tsv").write_text(f"name\tsha256\tsource\ngenes.tsv\t{digest}\thttps://example.org\n")
    table = tool.read_inputs(examples / "inputs.tsv")
    files = tool.examples(examples)["page"]
    assert tool.needs(files, table) == ["genes.tsv"]
    outputs = tool.run_page(files, tmp_path, inputs, table)
    assert outputs[files[0]] == "$ cut -f2 genes.tsv\nTP53\n"
    (inputs / "genes.tsv").write_text("ENSG00000141510\tTP53\n\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not the published file"):
        tool.run_page(files, tmp_path, inputs, table)
    with pytest.raises(RuntimeError, match="not in the inputs folder"):
        tool.run_page(files, tmp_path, None, table)


def test_the_pages_include_every_example_and_its_output_and_nothing_else() -> None:
    """Each example of ``docs/examples`` is shown on a page (or in ``README.rst``) with its output; each one shown exists.

    An example whose output is markup (a table it prints) is shown by its output alone, included as reStructuredText.

    Fails if an example is run but shown nowhere, if a page includes an example or output that does not exist, or if an
    example has no output written beside it.
    """
    tool = load_tool("make_doc_examples")
    pages = [DOCS.parent / "README.rst", *DOCS.rglob("*.rst")]
    included, as_markup = set(), set()
    for path in pages:
        text = path.read_text(encoding="utf-8")
        for name in re.findall(r"literalinclude:: (?:\.\./)*(?:docs/)?(examples/\S+)", text):
            assert (DOCS / name).is_file(), f"{path.name} includes {name}, which does not exist"
            included.add(name)
        for name in re.findall(r"^\.\. include:: (examples/\S+\.out)$", text, re.M):  # an output that is markup
            assert (DOCS / name).is_file(), f"{path.name} includes {name}, which does not exist"
            as_markup.add(name)
    for line in (DOCS.parent / "README.rst").read_text(encoding="utf-8").splitlines():
        marker = tool.README_MARKER.match(line)
        if marker:
            for example in (DOCS / "examples").glob(marker.group(1) + ".*"):
                included.add(example.relative_to(DOCS).as_posix())
    tool.read_inputs()
    for files in tool.examples().values():
        for example in files:
            name = example.relative_to(DOCS).as_posix()
            output = example.with_suffix(".out").relative_to(DOCS).as_posix()
            assert (DOCS / output).is_file(), f"{name} has no output; run tools/make_doc_examples.py"
            assert output in included | as_markup, f"{output} is shown on no page"
            if example.suffix == ".py" and output not in as_markup:
                assert name in included, f"{name} is shown on no page"


@needs_pig_tables
def test_measure_performance_times_a_fixed_sample_with_equal_answers(real_world) -> None:
    """The sample of single conversions is the same in two draws, holds every kind of identifier, and is answered alike.

    Fails if the sample depends on anything but the graph and the seed, or if the three runs answer differently.
    """
    tool = load_tool("measure_performance")
    world = real_world(PIG)
    graph = idtrack.API.graph_path(PIG, SNAPSHOT, world.repository)
    first, second = tool.sample(world.api), tool.sample(world.api)
    assert first == second and len(first) == len(set(first))
    assert any(s.startswith("ENSSSCG") for s, _, _ in first) and any(s.startswith("ENSSSCT") for s, _, _ in first)
    assert any(d is not None for _, _, d in first) and any(not s.startswith("ENS") for s, _, _ in first)
    measured = tool._conversions(graph)  # noqa: SLF001
    assert measured["strings"] == len(first) and measured["same_answers"]
    assert measured["median_ms"] <= measured["p99_ms"] <= 1000 * measured["slowest_s"]


def test_measure_performance_links_only_ensembl_tables_into_a_first_build(tmp_path) -> None:
    """The repository of a first build holds Ensembl's own tables, the index and the assembly mappings, and nothing derived.

    Fails if a table derived by an earlier build is linked (the first build would not compute it).
    """
    tool = load_tool("measure_performance")
    tables = tmp_path / "tables"
    folder = tables / "idtrack_tables" / "sus_scrofa_assembly-111"
    folder.mkdir(parents=True)
    for name in ("ens115_mysql_gene__cols=gene_id.h5", "ens115_relationcurrent.h5", "ens115_external-pairs_gene.h5"):
        (folder / name).write_bytes(b"x")
    (tables / "ensembl_https_index_sus_scrofa_assembly-111.json").write_text("{}")
    (tables / "assembly_chain" / "sus_scrofa").mkdir(parents=True)
    (tables / "assembly_chain" / "sus_scrofa" / "chain.json").write_text("{}")
    repository = tool.first_build_repository(tables, tmp_path / "work")
    linked = sorted(p.relative_to(repository).as_posix() for p in repository.rglob("*") if p.is_symlink())
    assert linked == [
        "assembly_chain/sus_scrofa/chain.json",
        "ensembl_https_index_sus_scrofa_assembly-111.json",
        "idtrack_tables/sus_scrofa_assembly-111/ens115_mysql_gene__cols=gene_id.h5",
    ]
    with pytest.raises(SystemExit, match="exists"):
        tool.first_build_repository(tables, tmp_path / "work")


def test_measure_performance_writes_the_pages_table_and_values_from_the_measures(tmp_path) -> None:
    """The table has a column per organism measured, in the page's order; the values are the measures, rounded.

    Fails if an organism's column is missing or out of order, a cell is not its measure, or a value is not written.
    """
    tool = load_tool("measure_performance")
    measures = tmp_path / "measures"
    measures.mkdir()
    graph = {
        "measure": "graph", "graph_bytes": 27_766_180, "fetch_s": 1.96, "load_s": 0.83, "rss_after_load_gb": 0.355,
        "per_second": 842.6, "median_ms": 0.873, "p99_ms": 1.81, "slowest_s": 0.6, "idtrack": "0.2.0",
    }  # fmt: skip
    build = {
        "measure": "build", "first_build_s": 694, "first_build_peak_gb": 1.76, "stored_build_s": 190,
        "stored_build_peak_gb": 1.7, "tables_bytes": 410_000_000, "graph_bytes": 27_766_180, "idtrack": "0.2.0",
    }  # fmt: skip
    for organism in ("homo_sapiens", "macaca_fascicularis"):
        (measures / f"graph_{organism}.json").write_text(json.dumps({**graph, "organism": organism}))
    (measures / "build_macaca_fascicularis.json").write_text(json.dumps({**build, "organism": "macaca_fascicularis"}))
    run = {"items": 30000, "seconds": 48.75, "peak_gb": 2.46}
    batch = {"measure": "batch", "organism": "homo_sapiens", "ids_given": run, "ids_default": run, "idtrack": "0.2.0"}
    (measures / "batch_homo_sapiens.json").write_text(json.dumps(batch))
    tool.page(measures, tmp_path / "out")
    rows = (tmp_path / "out" / "organisms.csv").read_text().splitlines()
    assert rows[0] == '"","Cynomolgus","Human"'
    assert rows[1] == '"First build (Ensembl\'s tables on disk)","12 min","not measured"'
    assert '"Graph file","27.8 MB","27.8 MB"' in rows
    assert '"Single conversions per second","843","843"' in rows
    assert "None of the other organisms' graphs was measured" in (tmp_path / "out" / "other.inc").read_text()
    (measures / "graph_danio_rerio.json").write_text(json.dumps({**graph, "organism": "danio_rerio"}))
    tool.page(measures, tmp_path / "out")
    assert (tmp_path / "out" / "organisms_other.csv").read_text().splitlines()[0] == '"","Zebrafish"'
    assert ":file: organisms_other.csv" in (tmp_path / "out" / "other.inc").read_text()
    values = (tmp_path / "out" / "values.inc").read_text()
    assert ".. |perf_batch_ids_default_s| replace:: 48.8 s" in values
    assert ".. |perf_batch_ids_given_rate| replace:: 615" in values
    assert ".. |perf_idtrack| replace:: 0.2.0" in values

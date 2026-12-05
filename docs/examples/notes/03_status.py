from idtrack.results import NOTE_CODES, ConversionTable
import re


def _rst(text: str) -> str:
    """The text as plain words of reStructuredText (its markup characters escaped)."""
    return re.sub(r"([\\*`|])", r"\\\1", text).replace("_ ", "\\_ ")


def note_table(rows: list) -> None:
    """Print a table of notes: for each code, its title, an example call (run on the graphs of this page) and the sentence of its
    first note, cut after 300 characters; where no call is given, what the note is about and its sentence with its
    values in angle brackets."""
    print(".. list-table::\n    :header-rows: 1\n    :widths: 20 14 7 22 37\n")
    print("    * - Code\n      - Title\n      - Tone\n      - Example\n      - Its sentence")
    for code, call, about in rows:
        tone, title = NOTE_CODES[code].tone, NOTE_CODES[code].title
        if call is None:
            example, sentence = about[0], about[1]
        else:
            found = eval(call, {"api": api, "pig": pig})  # noqa: S307 - the page's own calls
            results = list(found) if isinstance(found, ConversionTable) else [found]
            texts = [n.text for r in results for n in r.notes if n.code == code]
            if not texts:
                raise AssertionError(f"{call} gives no note {code}")
            text = texts[0]
            sentence = _rst(text if len(text) <= 300 else text[:300].rsplit(" ", 1)[0] + " …")
            shown = call.replace("api.", "").replace("pig.", "pig ")
            example = f"``{shown}``"
        print(f"    * - ``{code}``\n      - {_rst(title)}\n      - {tone}\n      - {example}\n      - {sentence}")

note_table(
    [
        ('not_in_graph', 'api.convert("ENSG00000000000")', None),
        ('unknown_version', 'api.convert("ENSG00000141510.3")', None),
        ('not_an_id_of_database', 'api.convert("ENSG00000141510", from_database="HGNC Symbol")', None),
        ('never_active', None, ('an Ensembl id whose versions are never active on an assembly that serves a release of the graph', '<id> is in the graph but never active on the assemblies that serve 48–116.')),
        ('no_gene_at_start', None, ('an identifier attached, at the release read, to no gene', 'At release <r>, <identifier> is attached to no gene.')),
        ('no_path_to_target', 'api.convert("ENSG00000072444", from_release=75, inference=False)', None),
        ('no_id_in_final_database', 'api.convert("ENSG00000239945", to_database="HGNC Symbol")', None),
        ('error', 'api.convert_many([None])', None),
        ('read_at_another_release', 'api.convert("ENSG00000242349", from_release=98)', None),
        ('version_not_judged', 'api.convert("P04637.2")', None),
    ]
)

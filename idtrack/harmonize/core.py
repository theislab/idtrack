"""The pure core of harmonization: how the features of one dataset convert, and which output features they give.

Functions of their arguments alone (no files, no AnnData): :py:func:`convert_features` converts feature names with an
:py:class:`idtrack.API` and names every gene reached; :py:func:`feature_table` classifies each input feature by its
conversion; :py:func:`output_plan` says which output feature each input becomes; :py:func:`tie_rule` and
:py:func:`taken_gene` say which rule made a tie and which gene of it an option takes, from the result's rows of
evidence alone. A web service can serve them for a list of names; :py:class:`idtrack.harmonize.HarmonizeFeatures`
applies them to ``.h5ad`` files.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from idtrack import ids, output
from idtrack.engine import defaults
from idtrack.engine.decide import first_exception, named
from idtrack.errors import IntegrityError, InvalidArgumentError
from idtrack.releases import ReleaseRange
from idtrack.results import NOTE_CODES, PLACE_CLASSES, ConversionResult, ConversionTable, EvidenceRow

#: Status of an output feature (``var["idtrack_status"]``); see :py:class:`HarmonizeFeatures`.
STATUSES = (
    "converted",
    "converted_no_final_id",
    "merged",
    "merged_no_final_id",
    "unconverted_merge_partner",
    "unconverted_tie",
    "unconverted_unresolved",
    "unconverted_not_in_graph",
    "unconverted_missing_value",
    "unconverted_error",
)

#: The rule that made a feature's answer a tie of several genes (the column ``tie`` of :py:func:`feature_table`,
#: ``var["idtrack_tie"]``): rule to meaning. Read from the result's rows of evidence by :py:func:`tie_rule`.
TIE_RULES: dict[str, str] = {
    "first_exception": (
        "The id read is still listed at the target release and one other gene holds strictly more of the transcripts it "
        "had at the release read (rule D): the tie of the id and that gene."
    ),
    "record": "Ensembl's gene record names several genes, the recorded successors (rule B).",
    "content": "The record names no gene and the transcripts of the gene read name several genes alike (rule B).",
    "place": "The record and the transcripts name no gene, and several genes lie at the identical place (rule B).",
    "shared_identifier": "Every kind of statement is silent and shared identifiers lead to several genes (rule J).",
    "readings": "The string is read as several genes at the release read, and their answers are joined.",
    "range": "Read at a range of releases, the releases give different answers (the note answers_differ_in_range).",
    "unstated": "The result states no rows of evidence from which the rule can be read.",
}

#: The options that take one gene of a tie (each off by default; :py:func:`taken_gene`): option to what it does.
TIE_OPTIONS: dict[str, str] = {
    "take_transcript_holder": (
        "For an id still listed whose transcripts of the release read are now mostly another gene's, within one "
        "assembly, take the gene that holds the transcripts: of the first exception's tie (a release given), and of an "
        "id that answers itself with the note id_kept_content_moved (a dataset dated from its own features)."
    ),
    "take_nearest_successor": (
        "For a tie of recorded successors, take the successor that lies at the old gene's nearest place, where exactly "
        "one lies nearest (identical before half before overlap)."
    ),
}

#: The columns of a conversion that :py:func:`feature_table` carries for each feature, as ``var`` carries them with
#: the prefix ``idtrack_`` (:py:data:`idtrack.results.STANDARD_COLUMNS` and the two words of a result's decision).
CONVERSION_COLUMNS: tuple[str, ...] = (
    "read_at",
    "route",
    "change",
    "decided_by",
    "agreement",
    "class",
    "record_answer",
    "candidates",
    "notes",
)

#: The columns of :py:func:`feature_table` that :py:func:`output_plan` carries onto each output feature, as text.
CARRIED: tuple[str, ...] = ("tie", "taken_by", *CONVERSION_COLUMNS)

_PERIOD = re.compile(r"^\s*[0-9]{4}(?:-[0-9]{1,2})?\s*$")


def reading_of(value: Any, where: str) -> int | ReleaseRange | str:
    """Return how a dataset is read, checked: a release, a range of releases, ``"infer"`` or a time of writing.

    Args:
        value: An integer release, a :py:class:`idtrack.releases.ReleaseRange`, ``"infer"``, a year or a month
            (``"2014"``, ``"2014-06"``: the time the dataset was written), or a range written as text (``"74-75"``).
        where: The name of the argument, for the error.

    Returns:
        int | ReleaseRange | str: The release, the range, ``"infer"``, or the year or month as written.

    Raises:
        idtrack.errors.InvalidArgumentError: For anything else.
    """
    if isinstance(value, ReleaseRange) or value == "infer":
        return value
    if isinstance(value, str) and _PERIOD.match(value):
        return value.strip()
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        try:
            found = ReleaseRange.parse(value)
        except InvalidArgumentError:
            found = None
        if found is not None:
            return found if found.first != found.last else found.first
    raise InvalidArgumentError(
        f"`{where}`={value!r} is no release, range of releases, 'infer', or year or month of writing "
        '(115, ReleaseRange(74, 75), "74-75", "infer", "2014", "2014-06").',
        argument=where,
        value=value,
    )


def _is_text(series: pd.Series) -> bool:
    """Return whether *series* holds text (``object`` dtype, or a pandas string dtype).

    Args:
        series: A column.

    Returns:
        bool: ``True`` for text.
    """
    return pd.api.types.is_object_dtype(series.dtype) or isinstance(series.dtype, pd.StringDtype)


def _holding_missing(series: pd.Series) -> pd.Series:
    """Return *series* in a dtype that can hold missing values of its kind.

    Integers become the nullable ``Int``/``UInt`` dtype of the same width and booleans ``boolean`` (missing value
    ``pd.NA``); every other dtype (float, text, categorical, datetime, nullable dtypes) already has a missing value
    and is returned unchanged.

    Args:
        series: A column.

    Returns:
        pandas.Series: The column, in a dtype with a missing value.
    """
    dtype = series.dtype
    if isinstance(dtype, np.dtype) and dtype.kind in "iu":
        return series.astype(pd.api.types.pandas_dtype(f"{'U' if dtype.kind == 'u' else ''}Int{8 * dtype.itemsize}"))
    if isinstance(dtype, np.dtype) and dtype.kind == "b":
        return series.astype("boolean")
    return series


def _missing_like(template: pd.Series, index: pd.Index) -> pd.Series:
    """Return a column of missing values of the kind of *template* (see :py:func:`_holding_missing`).

    Args:
        template: A column of the same name in another dataset.
        index: Index of the new column.

    Returns:
        pandas.Series: All values missing (``NaN``, ``pd.NA``, ``NaT`` or a missing category).
    """
    return pd.Series(index=index, dtype=_holding_missing(template.iloc[:0]).dtype)


def _read_dataset(
    api: Any,
    feature_names: list[str],
    reading: int | ReleaseRange | str,
    to_release: int,
    from_database: str | None,
    progress: bool,
) -> ConversionTable:
    """Convert a dataset's features to Ensembl genes at *to_release*, read as *reading* says: the one reading of a list.

    ``"infer"`` dates the dataset from its own features (:py:meth:`idtrack.API.date_list`) and, where it is datable
    (:py:attr:`idtrack.results.ListDate.datable`), reads every feature at the range found
    (:py:meth:`idtrack.API.convert_many`); a dataset that cannot be dated is read as without a release. A year or a
    month dates it within the releases in use then and, where it fits none of them, reads it at those releases (as
    ``idtrack convert --from-year``); a release or a range is read as given. The provenance of the table names what
    was given, the releases read and the dating.

    Args:
        api: An :py:class:`idtrack.API` with the graph.
        feature_names: The feature names.
        reading: A checked reading (:py:func:`reading_of`).
        to_release: The target release.
        from_database: The external database the names are meant as; ``None``: any.
        progress: Show a progress bar.

    Returns:
        ConversionTable: One result per feature, in order, with its provenance.
    """
    if not isinstance(reading, str):
        return api.convert_many(
            feature_names, reading, to_release, ids.GENE, from_database=from_database, progress=progress
        )
    if reading == "infer":
        dated = api.date_list(feature_names)
        releases = dated.range if dated.datable else None
        written = {}
    else:
        from idtrack.releases import in_use

        dated = api.date_list(feature_names, written=reading)
        releases = dated.range if dated.range is not None else in_use(reading)
        written = {"written": reading}
    table = api.convert_many(
        feature_names, releases, to_release, ids.GENE, from_database=from_database, progress=progress
    )
    options = {
        **table.provenance.options,
        "from_release": reading,
        **written,
        "read_at": None if releases is None else str(releases),
        "dating": dated.sentence,
    }
    return dataclasses.replace(table, provenance=dataclasses.replace(table.provenance, options=options))


def convert_features(
    api: Any,
    feature_names: list[str],
    to_release: int,
    to_database: str,
    from_release: int | ReleaseRange | str = "infer",
    from_database: str | None = None,
    progress: bool = False,
) -> tuple[ConversionTable, dict[str, list[str]]]:
    """Convert the feature names of one dataset to Ensembl genes, then name every gene of every answer.

    Which gene a feature is, is decided as Ensembl genes (the conversion asks for no other database), so the database
    of the output names never changes it. The names of a gene in that database depend on the gene, the database and
    the release only, so they are read from the gene itself (:py:meth:`idtrack.API.gene_to_database`: a few look-ups
    per gene, no search), for every gene of every answer, the genes of a tie included.

    Args:
        api: An :py:class:`idtrack.API` with the graph.
        feature_names: The feature names.
        to_release: The target release.
        to_database: The database of the output names.
        from_release: How the names are read (:py:func:`reading_of`): ``"infer"`` (default) dates the dataset from its
            own features and reads every feature at the range found where the dataset is datable, else as without a
            release; a year or a month (``"2014"``) dates it within the releases in use then; a release or a range
            reads it there. A feature the graph does not hold at any
            release read is read as without a release (``read_at_fallback``).
        from_database: The external database the names are meant as; ``None``: any.
        progress: Show a progress bar.

    Returns:
        tuple: The conversions (:py:class:`idtrack.results.ConversionTable`, one result per feature, in order; its
        provenance names the releases read and the dating) and ``{gene: final-database names}`` (sorted; empty for a
        gene without an id in the final database).

    Raises:
        idtrack.errors.InvalidArgumentError: For a *from_release* that is no release, range, ``"infer"`` or time of
            writing (:py:func:`reading_of`).
        idtrack.errors.InputError: For a release, a range or a database :py:meth:`idtrack.API.convert_many` or
            :py:meth:`idtrack.API.gene_to_database` refuses.
    """
    reading = reading_of(from_release, "from_release")
    results = _read_dataset(api, feature_names, reading, to_release, from_database, progress)
    genes = sorted({gene for result in results for gene in result.genes})
    if to_database == ids.GENE:
        return results, {gene: [gene] for gene in genes}
    return results, {gene: api.gene_to_database(gene, to_database, to_release)[0] for gene in genes}


def _genes_read(result: ConversionResult) -> set[str]:
    """Return the genes read the answer of a result rests on (:py:attr:`idtrack.results.ConversionResult.genes_read`)."""
    return set(result.genes_read)


def _rows_of(result: ConversionResult, gene_read: str) -> list[EvidenceRow]:
    """Return the rows of evidence of one gene read."""
    return [row for row in result.evidence if row.entry_gene == gene_read]


def tie_rule(result: ConversionResult) -> str | None:
    """Return the rule that made a result's answer a tie of several genes (a key of :py:data:`TIE_RULES`).

    A function of the result's fields and rows of evidence alone: a tie of the answers of a range's releases is
    ``range``; one of several genes read, ``readings``; for one gene read, the first exception where the record names
    one gene and the tie is the id's and the holder's (:py:func:`idtrack.engine.decide.first_exception`), else the
    first kind of statement in rule A's order (record, content, place, then a shared identifier) that names several
    genes (:py:func:`idtrack.engine.decide.named`); ``unstated`` where the result names no gene read, or where no kind
    of statement names several genes.

    Args:
        result: A conversion.

    Returns:
        str | None: The rule; ``None`` where the answer is not a tie of several genes.
    """
    if len(result.genes) < 2:
        return None
    if "answers_differ_in_range" in result.note_codes():
        return "range"
    read = _genes_read(result)
    if len(read) > 1:
        return "readings"
    if not read:
        return "unstated"
    said = named(_rows_of(result, next(iter(read))), result.assembly_relation)
    if len(said.get("record", ())) == 1 and _first_exception_pair(result) is not None:
        return "first_exception"
    for kind in ("record", "content", "place", "shared_identifier"):
        if len(said.get(kind, ())) > 1:
            return kind
    return "unstated"


def _first_exception_pair(result: ConversionResult) -> tuple[str, str] | None:
    """Return ``(the id read, the gene that holds its transcripts)`` where a result is the first exception's tie.

    The decision made the tie only with a release given and the identifier read there, so the rows are read so.
    """
    read = _genes_read(result)
    if len(read) != 1 or len(result.genes) != 2:
        return None
    (gene_read,) = read
    found = first_exception(_rows_of(result, gene_read), gene_read, True, result.assembly_relation)
    if found is None or found[0] != "id_kept_content_moved" or {found[1], found[2]} != set(result.genes):
        return None
    return found[1], found[2]


def _kept_moved(result: ConversionResult) -> tuple[str, str] | None:
    """Return ``(the id read, the gene that holds its transcripts)`` where an id answers itself and its content moved.

    The answer is the id read alone and the result carries the note ``id_kept_content_moved``; the rows of content
    name the gene that holds strictly more of the id's transcripts (:py:func:`idtrack.engine.decide.first_exception`).
    """
    read = _genes_read(result)
    if len(read) != 1 or len(result.genes) != 1 or "id_kept_content_moved" not in result.note_codes():
        return None
    (gene_read,) = read
    found = first_exception(_rows_of(result, gene_read), gene_read, True, result.assembly_relation)
    if found is None or found[0] != "id_kept_content_moved" or found[1] != result.genes[0]:
        return None
    return found[1], found[2]


def _nearest(result: ConversionResult) -> tuple[str, str] | None:
    """Return ``(gene, place class)`` of the one gene of a result's answer nearest the place of the gene read.

    The class of a gene is the nearest of its rows of place (``same_coordinates`` is identical; ``nearest_place``
    gives its class, :py:data:`idtrack.results.PLACE_CLASSES`); ``None`` where two genes are equally near or no gene
    of the answer has a row of place.
    """
    read = _genes_read(result)
    if len(read) != 1:
        return None
    order = list(PLACE_CLASSES)
    classes: dict[str, int] = {}
    for row in _rows_of(result, next(iter(read))):
        if row.gene not in result.genes:
            continue
        if row.kind == "same_coordinates":
            place = "identical"
        elif row.kind == "nearest_place" and row.place is not None:
            place = row.place
        else:
            continue
        classes[row.gene] = min(classes.get(row.gene, len(order)), order.index(place))
    if not classes:
        return None
    nearest = min(classes.values())
    genes = [gene for gene, rank in classes.items() if rank == nearest]
    return (genes[0], order[nearest]) if len(genes) == 1 else None


def taken_gene(
    result: ConversionResult, take_transcript_holder: bool = False, take_nearest_successor: bool = False
) -> tuple[str, str, str] | None:
    """Return the gene an option takes of a result's tie, by the option's written rule (:py:data:`TIE_OPTIONS`).

    A function of the result's notes and rows of evidence (the rows of content and of place that such an answer
    carries), never a second search: ``take_transcript_holder`` takes the gene that holds more of the transcripts the
    id read had at the release read, of the first exception's tie (:py:func:`tie_rule` gives ``first_exception``) and,
    within one assembly (:py:data:`idtrack.engine.defaults.FIRST_EXCEPTION_RELATIONS`), of an id that answers itself
    alone with the note ``id_kept_content_moved``; ``take_nearest_successor`` takes, of a tie of recorded successors
    (:py:func:`tie_rule` gives ``record``), the one gene whose rows of place lie nearest the old gene's place, in the
    order of :py:data:`idtrack.results.PLACE_CLASSES` (identical, half, overlap, apart), and nothing where two lie
    equally near or none has a row of place. No option applies to any other answer.

    Args:
        result: A conversion.
        take_transcript_holder: Apply the first option.
        take_nearest_successor: Apply the second option.

    Returns:
        tuple | None: ``(gene, option, why)``, *why* a sentence; ``None`` where no option given takes a gene.
    """
    rule = tie_rule(result)
    if rule == "first_exception" and take_transcript_holder:
        pair = _first_exception_pair(result)
        if pair is not None:
            kept, moved = pair
            return (
                moved,
                "take_transcript_holder",
                f"the tie of the id {kept} and {moved}, which holds more of its transcripts; take_transcript_holder "
                f"took {moved}",
            )
    if rule is None and take_transcript_holder and result.assembly_relation in defaults.FIRST_EXCEPTION_RELATIONS:
        pair = _kept_moved(result)
        if pair is not None:
            kept, moved = pair
            return (
                moved,
                "take_transcript_holder",
                f"the id {kept} is still listed and {moved} holds more of its transcripts; take_transcript_holder "
                f"took {moved}",
            )
    if rule == "record" and take_nearest_successor:
        found = _nearest(result)
        if found is not None:
            gene, place = found
            return (
                gene,
                "take_nearest_successor",
                f"a tie of the recorded successors {';'.join(result.genes)}; take_nearest_successor took {gene}, "
                f"the one nearest the old gene's place ({place})",
            )
    return None


#: The columns of :py:func:`feature_table`, in order.
FEATURE_COLUMNS: tuple[str, ...] = (
    "status",
    "reason",
    "ensembl_gene",
    "final_id",
    "final_id_alternatives",
    "own",
    "tie",
    "taken_by",
    *CONVERSION_COLUMNS,
)


def _conversion_columns(result: ConversionResult) -> dict[str, Any]:
    """Return the columns of :py:data:`CONVERSION_COLUMNS` of one result, as a conversion table writes them."""
    standard = output.row(result)
    return {
        **{column: standard[column] or None for column in CONVERSION_COLUMNS if column in standard},
        "decided_by": result.decided_by,
        "agreement": result.agreement,
        "candidates": standard["candidates"],
    }


def feature_table(
    feature_names: list[str],
    matchings: Sequence[ConversionResult],
    gene_names: dict[str, list[str]],
    take_transcript_holder: bool = False,
    take_nearest_successor: bool = False,
) -> pd.DataFrame:
    """Classify each input feature of one dataset by its conversion; a pure function of that dataset alone.

    A feature's gene is the gene of its conversion's answer (:py:attr:`idtrack.results.ConversionResult.genes`, the
    decision as Ensembl genes). An answer of several genes is a tie, kept unconverted, unless an option takes one of
    its genes by its written rule (:py:func:`taken_gene`, :py:data:`TIE_OPTIONS`; both off by default);
    ``take_transcript_holder`` also takes, within one assembly, for an id that answers itself with the note
    ``id_kept_content_moved``, the gene that holds its transcripts.

    Args:
        feature_names: The dataset's feature names, in file order.
        matchings: :py:meth:`idtrack.API.convert` results, one per feature, in the same order: a list of them, or the
            table :py:meth:`idtrack.API.convert_many` returns.
        gene_names: ``{ensembl_gene: names}``: the final-database names of every gene of every answer (empty: none).
        take_transcript_holder: Apply the option ``take_transcript_holder`` (:py:func:`taken_gene`).
        take_nearest_successor: Apply the option ``take_nearest_successor`` (:py:func:`taken_gene`).

    Returns:
        pandas.DataFrame: Indexed by the input names, in file order, with the columns ``status`` (one of
        ``"converted"``, ``"converted_no_final_id"``, ``"tie"``, ``"unresolved"``, ``"not_in_graph"``,
        ``"missing_value"``, ``"error"``), ``reason`` (for a feature without a gene, the text of the conversion's
        first note, :py:data:`idtrack.results.NOTE_CODES`; for a tie, its genes and its rule; for ``"converted"``
        missing, unless the feature had to be read at another release than the releases given because the graph does
        not hold it there, is a copy of another feature made unique by a single-cell tool, or was taken from a tie by
        an option), ``ensembl_gene`` (the gene at the target release when there is exactly one, or the one an option
        took), ``final_id`` (the gene's final-database name: the first in sorted order of *gene_names*),
        ``final_id_alternatives`` (the gene's other names, ``";"``-joined), ``own`` (the input names the gene itself:
        its stable id, or one of its final-database names, compared without case), ``tie`` (the rule that made a tie,
        :py:data:`TIE_RULES`; missing for an answer of one gene), ``taken_by`` (the option that took a gene of the
        tie, :py:data:`TIE_OPTIONS`; else missing), and the columns of :py:data:`CONVERSION_COLUMNS` (as a conversion
        table writes them, :py:data:`idtrack.results.STANDARD_COLUMNS`, and the result's ``decided_by`` and
        ``agreement``; missing where empty).

    Raises:
        idtrack.errors.IntegrityError: For a result whose query is not the feature at its position.
        ValueError: For a number of results that differs from the number of features.
    """
    rows = []
    for name, m in zip(feature_names, matchings, strict=True):
        if m.query_id != name:
            raise IntegrityError(f"Matching of {m.query_id!r} given for feature {name!r}.")
        genes = list(m.genes)
        row: dict[str, Any] = dict.fromkeys(FEATURE_COLUMNS)
        row.update(own=False, **_conversion_columns(m))
        if len(genes) > 1:
            row["tie"] = tie_rule(m)
        taken = taken_gene(m, take_transcript_holder, take_nearest_successor) if genes else None
        if m.error is not None and m.error.type == "MissingValueError":
            row.update(status="missing_value", reason=f"{m.error.message}")
        elif m.error is not None:
            row.update(status="error", reason=f"{m.error.type}: {m.error.message}")
        elif m.graph_id is None:
            row.update(status="not_in_graph", reason=_first_note(m, "not_in_graph"))
        elif not genes:
            row.update(status="unresolved", reason=_first_note(m, "no_path_to_target"))
        elif len(genes) > 1 and taken is None:
            row.update(status="tie", reason=f"a tie of {len(genes)} genes ({row['tie']}): {';'.join(genes)}")
        else:
            gene = genes[0] if taken is None else taken[0]
            names = sorted(gene_names.get(gene, []))
            resolved = ids.stable_id_of(m.graph_id or name).casefold()
            row.update(
                ensembl_gene=gene,
                final_id=names[0] if names else None,
                final_id_alternatives=";".join(names[1:]) or None,
                own=resolved in {ids.stable_id_of(gene).casefold(), *(n.casefold() for n in names)},
            )
            notes = []
            if taken is not None:
                row["taken_by"] = taken[1]
                notes.append(taken[2])
            copied = ids.NUMBERED_SUFFIX.match(name) if (m.match or "").startswith("copy:") else None
            if copied is not None:
                notes.append(f"a copy of the feature {copied.group(1)!r} made unique by a single-cell tool")
            if m.read_at_fallback:
                notes.append(f"not in the graph at the releases given ({m.read_at_given}); read at {m.read_at}")
            row["reason"] = "; ".join(notes) or None
            if names:
                row["status"] = "converted"
            else:
                no_name = "the gene has no id in the final database"
                row.update(
                    status="converted_no_final_id", reason=f"{no_name}; {row['reason']}" if row["reason"] else no_name
                )
        rows.append(row)
    return pd.DataFrame(rows, index=pd.Index(feature_names, dtype=object), columns=list(FEATURE_COLUMNS))


def _first_note(result: ConversionResult, code: str) -> str:
    """Return the text of a result's first note; without one, the meaning of *code* (:py:data:`NOTE_CODES`)."""
    return result.notes[0].text if result.notes else NOTE_CODES[code].meaning


def _text_or_none(value: Any) -> str | None:
    """Return a table cell as text, or ``None`` for a missing value (pandas stores a missing text as NaN)."""
    return None if value is None or (isinstance(value, float) and value != value) else str(value)


def output_plan(table: pd.DataFrame, merge: str, keep_unconverted: bool) -> pd.DataFrame:
    """Decide the output features of one dataset from its :py:func:`feature_table` (a pure function of it).

    Rules (also in :py:class:`HarmonizeFeatures`):

    * A gene reached by exactly one input feature is one output feature named by the gene (``"converted"``, or
      ``"converted_no_final_id"`` when the gene has no final-database id).
    * A gene reached by several input features ("n-to-1"): with ``merge="sum"`` one output feature named by the gene
      whose values are the sum of theirs (``"merged"``/``"merged_no_final_id"``); with ``merge="flag"``, if exactly
      one of them names the gene itself (``own``) it becomes the gene's feature and the others stay under their
      input names as ``"unconverted_merge_partner"``; otherwise all stay under their input names as
      ``"unconverted_merge_partner"`` and the gene has no output feature.
    * Every other input feature stays under its input name (``"unconverted_tie"``, ``"unconverted_unresolved"``,
      ``"unconverted_not_in_graph"``, ``"unconverted_missing_value"``, ``"unconverted_error"``) when
      *keep_unconverted*, and is left out otherwise; merge partners are always kept.
    * An input name kept unconverted that equals the name of a converted output feature is renamed
      ``"unconverted:<name>"``.

    Args:
        table: Output of :py:func:`feature_table`.
        merge: ``"sum"`` or ``"flag"``.
        keep_unconverted: Keep the unconverted features (see above).

    Returns:
        pandas.DataFrame: One row per output feature, in the order of its first input feature, indexed by the output
        name, with the columns ``sources`` (list of input positions), ``query_ids`` (``";"``-joined input names),
        ``status``, ``reason``, ``ensembl_gene``, ``final_id``, ``final_id_alternatives``, and :py:data:`CARRIED`
        (``tie``, ``taken_by`` and the columns of :py:data:`CONVERSION_COLUMNS`) as text: the input feature's value,
        or for a feature of several inputs each input's value in the order of ``query_ids``, ``";"``-joined (an empty
        place where an input has none); missing where no input has one.

    Raises:
        idtrack.errors.IntegrityError: For two output features of one name (a fault of the package).
    """
    converted = table["status"].isin(["converted", "converted_no_final_id"])
    groups: dict[str, list[int]] = {}
    for position, (gene, is_converted) in enumerate(zip(table["ensembl_gene"].tolist(), converted.tolist())):
        if is_converted:
            groups.setdefault(gene, []).append(position)
    names = table.index.tolist()
    statuses = table["status"].tolist()
    final_ids = table["final_id"].tolist()
    alternatives = table["final_id_alternatives"].tolist()
    genes_of = table["ensembl_gene"].tolist()
    owns = table["own"].tolist()
    reasons = [_text_or_none(value) for value in table["reason"].tolist()]
    carried = {column: [_text_or_none(value) for value in table[column].tolist()] for column in CARRIED}
    rows: list[dict[str, Any]] = []
    first_of_gene: dict[str, int] = {}

    def _gene_row(gene: str, sources: list[int], status: str, reason: str | None) -> dict[str, Any]:
        first = sources[0]
        return {
            "name": gene,
            "sources": sources,
            "query_ids": ";".join(names[s] for s in sources),
            "status": status,
            "reason": reason,
            "ensembl_gene": gene,
            "final_id": final_ids[first],
            "final_id_alternatives": alternatives[first],
            **_carried(sources),
        }

    def _kept_row(position: int, status: str, reason: str | None, gene: str | None) -> dict[str, Any]:
        return {
            "name": names[position],
            "sources": [position],
            "query_ids": names[position],
            "status": status,
            "reason": reason,
            "ensembl_gene": gene,
            "final_id": None,
            "final_id_alternatives": None,
            **_carried([position]),
        }

    def _carried(sources: list[int]) -> dict[str, str | None]:
        found = {}
        for column in CARRIED:
            values = [carried[column][s] for s in sources]
            found[column] = None if all(v is None for v in values) else ";".join(v or "" for v in values)
        return found

    for position in range(len(names)):
        status = statuses[position]
        if status in ("converted", "converted_no_final_id"):
            gene = genes_of[position]
            sources = groups[gene]
            suffix = "" if status == "converted" else "_no_final_id"
            if len(sources) == 1:
                rows.append(_gene_row(gene, sources, status, reasons[position]))
                continue
            partners = ";".join(names[s] for s in sources)
            if merge == "sum":
                if gene not in first_of_gene:
                    first_of_gene[gene] = position
                    reason = f"sum of {len(sources)} input features: {partners}"
                    rows.append(_gene_row(gene, sources, f"merged{suffix}", reason))
                continue
            own = [s for s in sources if owns[s]]
            if len(own) == 1 and own[0] == position:
                rows.append(_gene_row(gene, [position], status, f"kept as the gene itself among: {partners}"))
            else:
                reason = f"shares the gene {gene} with: {partners}"
                rows.append(_kept_row(position, "unconverted_merge_partner", reason, gene))
        elif keep_unconverted:
            rows.append(_kept_row(position, f"unconverted_{status}", reasons[position], None))

    plan = pd.DataFrame(rows)
    if plan.empty:
        return pd.DataFrame(
            columns=[
                "sources", "query_ids", "status", "reason", "ensembl_gene", "final_id", "final_id_alternatives",
                *CARRIED,
            ],
            index=pd.Index([], dtype=object),
        )  # fmt: skip
    gene_names_out = set(plan.loc[~plan["status"].str.startswith("unconverted"), "name"])
    clash = plan["status"].str.startswith("unconverted") & plan["name"].isin(gene_names_out)
    plan.loc[clash, "name"] = "unconverted:" + plan.loc[clash, "name"]
    plan = plan.set_index("name")
    plan.index.name = None
    if plan.index.duplicated().any():
        raise IntegrityError(f"Output features named twice: {plan.index[plan.index.duplicated()].tolist()[:10]}.")
    return plan


__all__ = [
    "CARRIED",
    "CONVERSION_COLUMNS",
    "FEATURE_COLUMNS",
    "STATUSES",
    "TIE_OPTIONS",
    "TIE_RULES",
    "convert_features",
    "feature_table",
    "output_plan",
    "reading_of",
    "taken_gene",
    "tie_rule",
]

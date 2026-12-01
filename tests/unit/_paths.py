"""The engine's raw steps of an explained path, to compare a conversion's path with the steps the search took."""

from idtrack.results import ExplainedPath


def raw_steps(path: ExplainedPath, indices: tuple[int, ...]) -> list[list]:
    """Return steps as the engine records them (lists).

    Args:
        path: The explanation.
        indices: Step indices.

    Returns:
        list[list]: ``[source, target, key]``, ``[source, target, 0, release]``, ``[None, gene, None]`` or, for a step of
        another kind of statement, ``[gene read, gene, kind]``.
    """
    out: list[list] = []
    for index in indices:
        step = path.steps[index]
        if step.kind == "identity":
            out.append([None, step.target, None])
        elif step.kind in ("history", "self_loop"):
            out.append([step.source, step.target, step.key])
        elif step.kind in (
            "kept_transcript",
            "transcript_history",
            "kept_translation",
            "translation_history",
            "same_coordinates",
            "record_key",
        ):
            out.append([step.source, step.target, step.kind])
        else:
            out.append([step.source, step.target, 0, step.release])
    return out

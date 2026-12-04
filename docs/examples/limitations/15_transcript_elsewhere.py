api = human
result = api.convert("ENST00000329244", from_release=48)
print(result.status, result.targets(), "read at", result.read_at, [note.code for note in result.notes])
# The transcript ids (without version) of the first release, each asked at that release: those read at another release.
first = api.releases()[0]
transcripts = sorted({
    api.graph.base_id(node) for node in api.graph.nodes
    if api.graph.node_type(node) == "ensembl_transcript" and api.graph.is_active(node, first)
})
elsewhere = [r.query_id for r in api.convert_many(transcripts, from_release=first) if r.read_at_fallback]
print(len(elsewhere), "of", len(transcripts), "transcript ids of", first, "e.g.", elsewhere[:3])

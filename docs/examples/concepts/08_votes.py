mouse = API.open("mouse")
result = mouse.convert("ENSMUSG00000067562", from_release=48)
print(result.targets(), result.decided_by, result.note_codes())
for row in result.evidence:
    if row.kind == "kept_transcript":  # a transcript of release 48, held at the target release by another gene
        place = mouse.graph.place_class(row.entry_gene, row.read_release, row.gene, row.held_release)
        print(row.gene, row.objects, "votes:", row.votes, "place:", place)

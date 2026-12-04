mouse = API.open("mouse")
cases = [
    ("Trp53", {}),
    ("Trp53", {"to_database": "RefSeq_mRNA"}),
    ("ENSMUSG00000001417", {}),
    ("ENSMUSG00000021874", {}),
    ("ENSMUSG00000090104", {}),
]
for query, options in cases:
    result = mouse.convert(query, **options)
    print(query, options or "", result.status, result.targets())
    if query == "ENSMUSG00000001417":
        for candidate in result.view("best"):
            places = {row.place for row in result.evidence_of(candidate.gene) if row.kind == "nearest_place"}
            print("   ", candidate.gene, "holds", candidate.content, "of the transcripts; place", sorted(places))

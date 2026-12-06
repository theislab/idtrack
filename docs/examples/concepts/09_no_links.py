result = api.convert("XM_001719071", to_release=116, to_database="HGNC Symbol", explain=True)
print(result.status, result.targets())
for candidate in result.view("all"):
    if not candidate.links:  # a candidate that only rows that do not vote name
        end = result.path.steps[candidate.path[-1]].target
        print(candidate.gene, candidate.best, candidate.links, candidate.route, "| path ends at", end)
        for row in result.evidence_of(candidate.gene):
            place = api.graph.place_class(row.entry_gene, row.read_release, row.gene, row.held_release)
            print("   ", row.kind, row.objects, "votes:", row.votes, "read as:", row.entry_gene, "place:", place)

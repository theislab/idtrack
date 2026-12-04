result = pig.convert("ENSSSCG00000010099", from_release=106, explain=True)
print(result.status, result.targets(), result.record_answer)
for candidate in result.best:
    print("  ", candidate.gene, "transcripts held:", candidate.content)
# Gene versions read at their first release whose record leads to several genes at the snapshot release.
for name, api in graphs.items():
    by_release = {}
    for node in gene_versions(api):
        by_release.setdefault(min(api.graph.active_releases(node)), []).append(node)
    statuses = Counter(
        r.status
        for release, nodes in sorted(by_release.items())
        for r in api.convert_many(sorted(nodes), from_release=release)
        if r.record_answer and len(r.record_answer) > 1
    )
    print(name, sum(statuses.values()), dict(statuses))

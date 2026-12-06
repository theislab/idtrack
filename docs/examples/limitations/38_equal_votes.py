# Gene ids listed at the snapshot release, each read at the first release of each of its versions, whose transcripts of
# that release one other gene holds as much as the id itself, counted by the content's votes (Candidate.content); and
# of them, those whose answer carries the note id_kept_content_moved. Ids no other gene holds a transcript of are not
# converted.
for name, api in graphs.items():
    graph, snapshot = api.graph, api.releases()[-1]
    pairs, noted = 0, 0
    for node in sorted(gene_versions(api)):
        stable = graph.base_id(node)
        first = min(graph.active_releases(node))
        if first == snapshot or not graph.versions_at(stable, snapshot):
            continue
        holders = {graph.base_id(h.gene) for part in graph.parts_of(node, first)
                   for h in graph.holders_of_part(graph.base_id(part), snapshot)}
        if not holders - {stable}:
            continue
        result = api.convert(stable, from_release=first)
        votes = {graph.base_id(c.gene): c.content[0] for c in result.candidates if c.content}
        own = votes.pop(stable, 0)
        if own and len(votes) == 1 and max(votes.values()) == own:
            pairs += 1
            noted += "id_kept_content_moved" in result.note_codes()
    print(name, f"{pairs:,} pairs of an id and a release, {noted} with the note")
result = human.convert("ENSG00000276468", from_release=76)
print(result.targets(), [(c.gene, c.content) for c in result.view("all")], result.note_codes())

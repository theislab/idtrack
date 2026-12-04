# The copies on patches and alternative loci whose history ends, and the links through a shared identifier that the
# search considered from them, by where the other gene lies and whether the rules took the link.
for name in ("human", "mouse"):
    api = graphs[name]
    copies = [
        r for gene, r in ended[name].items()
        if api.graph.is_non_reference(version_at(api, gene, r.read_at.last), r.read_at.last)
    ]
    links = {}
    for result in copies:
        for check in result.path.shared_identifiers:
            if api.graph.is_non_reference(check.source, result.read_at.last):
                links[(check.source, check.target)] = (check.places, "taken" if check.taken else "refused")
    print(name, len(copies), "copies;", sorted(Counter(links.values()).items()))

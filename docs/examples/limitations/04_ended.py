# Every stable gene id whose history ends before the snapshot release, asked at its last release to the snapshot;
# kept are those whose gene record names no gene there (the answer, if any, is IDTrack's inference).
asked, ended = {}, {}
for name, api in graphs.items():
    snapshot = api.releases()[-1]
    asked[name] = {
        gene: api.convert(gene, from_release=release, explain=True)
        for gene, release in sorted(last_releases(api).items())
        if release < snapshot
    }
    ended[name] = {gene: result for gene, result in asked[name].items() if not result.record_answer}
    print(name, len(asked[name]), "gene ids end before", snapshot, "and", len(ended[name]), "of them without a recorded gene")

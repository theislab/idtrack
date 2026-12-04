# Up to 1,500 committee symbols per organism (seeded), each asked at a release at which the committee names a gene with
# it: the best answers that hold a gene the committee does not give the name there, and of them the ties.
import random

for name, api in graphs.items():
    named = {}
    for node in gene_versions(api):
        for match in api.names_of(node):
            if match.database == committee[name] and not match.synonym:
                for release in match.releases:
                    named.setdefault((match.name, release), set()).add(node)
    pairs = sorted(named)
    sample = random.Random(115).sample(pairs, min(1500, len(pairs)))
    other = tie = 0
    for symbol, release in sample:
        result = api.convert(symbol, from_release=release, to_release=release)
        if any(candidate.gene not in named[(symbol, release)] for candidate in result.best):
            other += 1
            tie += result.tie
    print(name, other, "of", len(sample), "best answers hold another gene;", tie, "of them ties")

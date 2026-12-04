for query, start in (("CAV1-1", None), ("CAV1-1", 98)):
    result = cynomolgus.convert(query, from_release=start)
    print(query, start, "|", result.status, result.targets(), result.read_at, result.match)
print([r.targets() for r in cynomolgus.convert_many(["CAV1", "CAV1-1"])])
print("FY.1", human.convert("FY.1").targets(), human.convert("FY.1").match)
# The names of the snapshot release with -1, .1 or _1 after them, each asked alone: those that answer a synonym of a
# gene the name does not name.
for name, api in graphs.items():
    named = names_at(api, api.releases()[-1], {committee[name], "NCBI gene (formerly Entrezgene)", "UniProtKB Gene Name"})
    strings = {n + suffix: genes for n, genes in named.items() for suffix in ("-1", ".1", "_1")}
    other = [
        r.query_id
        for r in api.convert_many(sorted(strings))
        if r.match and r.match.startswith("synonym") and r.targets() and not set(r.targets()) & strings[r.query_id]
    ]
    print(name, len(other), "of", len(strings), "strings, e.g.", other[:3])

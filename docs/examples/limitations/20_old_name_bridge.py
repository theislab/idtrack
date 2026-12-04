# The names (a symbol, UniProt's gene name, a clone-based name) that a database gives a human gene whose history ends
# without a recorded gene, each read at the gene's last release: those that only a bridge answers.
api = human
databases = {"HGNC Symbol", "NCBI gene (formerly Entrezgene)", "UniProtKB Gene Name", "Clone_based_ensembl_gene",
             "Clone_based_vega_gene"}
names = sorted(
    (match.name, result.read_at.last)
    for gene, result in ended["human"].items()
    for match in api.names_of(version_at(api, gene, result.read_at.last), result.read_at.last)
    if match.database in databases and not match.synonym
)
by_release = {}
for name, release in names:
    by_release.setdefault(release, []).append(name)
bridged = sorted(
    (result.query_id, release, result.targets())
    for release, strings in sorted(by_release.items())
    for result in api.convert_many(sorted(set(strings)), from_release=release)
    if result.decided_by == "shared_identifier"
)
print(len(bridged), "of", len(set(names)), "names, e.g.", bridged[:2])
name, release, _ = bridged[0]
print(name, release, "without inference:", api.convert(name, from_release=release, inference=False).status)

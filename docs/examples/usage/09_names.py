spans = {}
for m in api.genes_named("TP53"):  # one NameMatch per name, gene version and database, with its releases
    spans.setdefault((m.database, m.synonym, m.gene.split(".")[0]), []).extend(m.releases)
for (database, synonym, gene), releases in sorted(spans.items()):
    print(f"{database:<32} {'synonym' if synonym else 'name':<8} {gene} {min(releases)} to {max(releases)}")

# Gene ids whose history ends and splits (several genes in view "all"), each converted at its last release to every
# external database of the snapshot release: the pairs answered with no id although a gene of view "all" carries one.
for name, api in graphs.items():
    databases = [d for d in api.final_databases() if d not in ("ensembl_gene", "base_ensembl_gene")]
    split = {gene: r for gene, r in asked[name].items() if len(r.targets("all")) > 1}
    pairs = Counter()
    for gene, result in split.items():
        for database in databases:
            answer = api.convert(gene, from_release=result.read_at.last, to_database=database)
            if answer.status == "no_target" and any(api.gene_to_database(g, database)[0] for g in result.targets("all")):
                pairs[gene] += 1
    print(name, len(pairs), "of", len(split), "split ids,", sum(pairs.values()), "pairs of id and database")

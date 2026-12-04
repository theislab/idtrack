# Gene ids whose history ends without a recorded gene and that carried, at their last release, an accession (NCBI
# gene, UniProt, miRBase) that another gene carries at the snapshot release: is the answer that gene?
accessions = {"EntrezGene", "UniProtKB/Swiss-Prot", "UniProtKB/TrEMBL", "miRBase"}
for name, api in graphs.items():
    holders = names_at(api, api.releases()[-1], accessions)
    kinds, first = Counter(), None
    for gene, result in ended[name].items():
        version = version_at(api, gene, result.read_at.last)
        carried = {m.name for m in api.names_of(version, result.read_at.last) if m.database in accessions}
        holding = {g for accession in carried for g in holders.get(accession, ())}
        if holding:
            answer = set(result.targets())
            kind = "nothing" if not answer else "that gene" if answer & holding else "another gene"
            kinds[kind] += 1
            if kind == "another gene" and first is None:
                first = (gene, result.read_at.last, sorted(answer), sorted(holding))
    print(name, sum(kinds.values()), dict(kinds), "e.g.", first)

print(human.genes_named("GNECO:0000312|HGNC:HGNC:11125}"))
# The synonyms that end a piece of UniProt's evidence text: a closing brace without its opening one.
for name, api in graphs.items():
    pieces = {
        match.name
        for node in gene_versions(api)
        for match in api.names_of(node)
        if match.synonym and "}" in match.name and "{" not in match.name
    }
    print(name, len(pieces), sorted(pieces)[:2])

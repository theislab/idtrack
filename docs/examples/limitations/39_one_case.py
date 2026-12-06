# Mouse: a string in one letter case that a link gives one gene exactly so as its name (not a synonym) at a release,
# where MGI writes the same letters in mixed case as another gene's symbol there. Read at that release, what answers?
spellings = {}  # the letters without case: every name of a link that writes them
for node in gene_versions(mouse):
    for match in mouse.names_of(node):
        spellings.setdefault(match.name.casefold(), []).append(match)


def one_case(text):
    return text in (text.upper(), text.lower())


cases = {}  # (string, release): the genes of MGI's symbol
for matches in spellings.values():
    for symbol in matches:
        if symbol.database != committee["mouse"] or symbol.synonym or one_case(symbol.name):
            continue
        symbol_gene = mouse.graph.base_id(symbol.gene)
        for name in matches:
            common = set(symbol.releases) & set(name.releases)
            if not name.synonym and one_case(name.name) and common and mouse.graph.base_id(name.gene) != symbol_gene:
                cases.setdefault((name.name, max(common)), set()).add(symbol_gene)
answered = Counter()
for (text, release), symbol_genes in sorted(cases.items()):
    genes = {mouse.graph.base_id(target) for target in mouse.convert(text, from_release=release).targets()}
    answered["MGI's gene" if symbol_genes & genes else "other genes only" if genes else "no gene"] += 1
print(f"{len(cases):,} strings with a release:", dict(answered))
for text, database in (("SNORD12", None), ("Snord12", None), ("SNORD12", committee["mouse"])):
    result = mouse.convert(text, from_release=71, from_database=database)
    print(text, database, "read at 71:", result.status, result.targets())

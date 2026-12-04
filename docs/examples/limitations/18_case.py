for query, database in (("afp", None), ("Has2", None), ("afp", "VGNC Symbol")):
    result = pig.convert(query, from_database=database)
    print(query, database or "", "|", result.status, result.targets(), result.match)
# The committee's symbols of the snapshot release that name one gene, each typed in small letters and with a capital
# first: those that answer another gene.
for name in ("pig", "rhesus", "cynomolgus", "human"):
    api = graphs[name]
    symbols = {s: genes for s, genes in names_at(api, api.releases()[-1], {committee[name]}).items() if len(genes) == 1}
    other = sorted({
        symbol
        for symbol, genes in symbols.items()
        for typed in {symbol.lower(), symbol.capitalize()} - {symbol}
        if (targets := set(api.convert(typed).targets())) and not targets & genes
    })
    print(name, len(other), "of", len(symbols), "symbols, e.g.", other[:3])

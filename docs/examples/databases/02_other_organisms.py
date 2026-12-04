for organism in ("pig", "rhesus", "cynomolgus"):
    names = API.open(organism).graph.record.database_names
    print(organism, "HGNC Symbol", names["HGNC Symbol"])
    print("  refiled:", sorted(name for name, held in names.items() if set(held) != {name}))

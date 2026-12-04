# Per database, the share of the pairs of consecutive releases of one link in which the version differs (per cent);
# above half, the database's number counts the record's edits and a typed version is not judged.
for organism in ["pig", "rhesus", "cynomolgus", "mouse", "human"]:
    graph = API.open(organism).graph
    shares = graph.version_change_shares()
    print(organism)
    for database, (pairs, differ) in sorted(shares.items()):
        if pairs:
            judged = "not judged" if database in graph.edit_counter_databases() else "judged"
            print(f"    {database:<32} {100 * differ / pairs:5.1f} % of {pairs:>9,} pairs  {judged}")

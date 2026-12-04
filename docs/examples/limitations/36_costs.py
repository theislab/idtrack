# The names that Ensembl displays for the most genes: how many genes each reaches.
for api, query in ((cynomolgus, "Metazoa_SRP"), (cynomolgus, "RF00026"), (rhesus, "Metazoa_SRP"), (rhesus, "U6"), (pig, "U6")):
    result = api.convert(query)
    print(api.describe().organism, query, "|", result.status, len(result.targets("all")), "genes")

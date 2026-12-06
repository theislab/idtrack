import time

# The names that Ensembl displays for the most genes: how many genes each reaches, and how long one call takes.
for api, query in ((cynomolgus, "Metazoa_SRP"), (cynomolgus, "RF00026"), (rhesus, "Metazoa_SRP"), (rhesus, "U6"), (pig, "U6")):
    started = time.perf_counter()
    result = api.convert(query)
    seconds = time.perf_counter() - started
    print(api.describe().organism, query, "|", result.status, len(result.targets("all")), f"genes, {seconds:.1f} s")

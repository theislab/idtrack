genes = ["TP53", "BRCA1", "EGFR", "KRAS", "MYC", "NOT_A_GENE"]
results = api.convert_many(genes)  # progress=True shows a progress bar
for gene, result in zip(genes, results):
    print(f"{gene:<10} {result.status:<10} {', '.join(result.targets())}")
print(results.summary()["status"])

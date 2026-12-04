table = api.convert_many(["TP53", "GNB2L1", "NAA38", "HIST1H4A", "ENSG00000237683"], from_release=75)
for result in table:
    print(f"{result.query_id:<16} {str(result.change):<11} {', '.join(result.genes)}")
print({k: v for k, v in table.summary()["change"].items() if v})

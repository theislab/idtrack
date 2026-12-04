mouse = API.open("mouse")
for gene, result in zip(["Trp53", "Brca1", "Egfr"], mouse.convert_many(["Trp53", "Brca1", "Egfr"])):
    print(gene, result.targets())

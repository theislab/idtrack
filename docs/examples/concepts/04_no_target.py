pig = API.open("pig")
result = pig.convert("PSME1", to_database="VGNC Symbol")
print(result.status, result.genes, result.targets())

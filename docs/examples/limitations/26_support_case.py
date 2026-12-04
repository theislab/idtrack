result = mouse.convert("Adora3", from_release=62, to_release=62)
print(result.status, result.targets(), "all:", result.targets("all"))
for candidate in result.candidates:
    print("  ", candidate.gene, candidate.best, candidate.entry_databases)

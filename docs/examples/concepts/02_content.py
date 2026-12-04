result = api.convert("ENSG00000199004", from_release=84)
print(result.targets(), result.decided_by, [c.content for c in result.view("best")])

from idtrack.releases import ReleaseRange

result = api.convert("NAA38", from_release=ReleaseRange(74, 77), to_database="HGNC Symbol")
print(result.status, result.read_at, result.genes)
print(result.notes[-1].text)
same = api.convert("ENSG00000161570", from_release=ReleaseRange(74, 76))
print(same.status, same.read_at, same.read_at_given, same.genes)

api = human
result = api.convert("ENSG00000115934", from_release=61, to_release=116)
print(result.status, result.targets(), [note.code for note in result.notes])
print(result.notes[0].text)

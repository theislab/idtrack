from idtrack import API

api = API.open("human")
pig = API.open("pig")
r = api.convert("NAA38", from_release=75, to_database="HGNC Symbol")
print(r.change, r.target)
for note in r.notes:
    print(note.tone, note.code)
    print(note.text)

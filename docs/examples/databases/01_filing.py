from idtrack import API

api = API.open("human")
for name, held in api.graph.record.database_names.items():
    if set(held) != {name}:
        print(name, held)

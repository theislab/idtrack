from idtrack import API

api = API.open("human")
result = api.convert("1-Mar")
print(result.status, [(o.graph_id, o.reason, o.genes) for o in result.other_readings][:1])

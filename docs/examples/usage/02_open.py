from idtrack import API

api = API.open("human")  # the graph the repository holds, without network
print(api.describe().organism, api.releases()[0], "to", api.releases()[-1])

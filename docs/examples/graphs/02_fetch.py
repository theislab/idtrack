from idtrack import API

api = API.fetch("human")  # the newest graph this version lists; API.fetch("human", 116) pins the release
print(api.provenance().graph_digest)

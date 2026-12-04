from idtrack import API

api = API.fetch("human")  # downloaded once into the repository (./idtrack_cache), then loaded from there
print(api.convert("TP53").targets())
print(api.convert("ENSG00000141510", from_release=100, to_database="HGNC Symbol").targets())

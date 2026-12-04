import json

# card.json, its fields, the dating shortened to its range and sentence
with open("card.json") as handle:
    card = json.load(handle)
card["dated"] = {key: card["dated"][key] for key in ("range", "assembly", "datable", "sentence")}
print(json.dumps({key: card[key] for key in ("sha256", "size", "dated", "fates", "two_tokens")}, indent=1))

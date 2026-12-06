# The same string alone and beside the item it extends: a batch reads an item by the others only where it is a copy.
for batch in (["Y-RNA-2"], ["Y-RNA", "Y-RNA-2"]):
    result = list(api.convert_many(batch))[-1]
    print(batch, "|", result.match, result.graph_id, "at", result.read_at, result.status, len(result.genes), "genes")

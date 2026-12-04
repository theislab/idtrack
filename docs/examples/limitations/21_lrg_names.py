api = human
for query, start in (("ORAI1", 65), ("ORAI1", None), ("LRG_93", None)):
    result = api.convert(query, from_release=start)
    print(query, start or "", "|", result.status, result.targets(), [note.code for note in result.notes])
# The committee's symbols of release 65, each read there and converted to the snapshot: those answered with an LRG record.
symbols = sorted(names_at(api, 65, {committee["human"]}))
records = [r.query_id for r in api.convert_many(symbols, from_release=65) if any(t.startswith("LRG_") for t in r.targets())]
print(len(records), "of", len(symbols), "symbols:", records)

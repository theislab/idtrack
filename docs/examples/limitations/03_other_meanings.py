# The committee's symbols of the snapshot release, each read without a release: those with another meaning at other
# releases that answers another gene, listed beside the answer.
for name in ("human", "mouse"):
    api = graphs[name]
    symbols = sorted(names_at(api, api.releases()[-1], {committee[name]}))
    several = [
        result.query_id
        for result in api.convert_many(symbols)
        if any(r.reason == "other_release" and set(r.genes) - set(result.targets()) for r in result.other_readings)
    ]
    print(name, len(several), "of", len(symbols), "symbols, e.g.", several[:3])

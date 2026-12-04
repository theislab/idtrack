origin = releases.provenance()
print(origin["retrieved"], origin["sources"]["ens_release"]["release"], [d["release"] for d in origin["disagreements"]])
print(origin["disagreements"][0])
both = [date.release for date in releases.release_dates().values() if len(date.sources) == 2]
print(len(both), "releases both sources state:", both[0], "to", both[-1])

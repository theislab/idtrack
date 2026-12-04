api = human
for result in (api.convert("RNR1"), api.convert("RNR1", from_release=90)):
    print(result.read_at, result.status, result.targets(), result.match)
    for reading in result.other_readings:
        print("   beside it:", reading.reason, reading.genes, reading.releases)

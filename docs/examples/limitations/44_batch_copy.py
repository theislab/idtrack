# Pig "BHMT-2" alone and in a batch beside "BHMT": the graph spells the name's node "bhmt-2", and in the batch the item
# is taken for a copy of "BHMT", although it is a name of releases 67 to 82. With the release given, the two agree.
results = {
    "alone": pig.convert("BHMT-2"),
    "in a batch": pig.convert_many(["BHMT", "BHMT-2"])[1],
    "alone, at 67": pig.convert("BHMT-2", from_release=67),
    "in a batch, at 67": pig.convert_many(["BHMT", "BHMT-2"], from_release=67)[1],
}
for label, result in results.items():
    print(label, result.targets(), result.match, result.graph_id)

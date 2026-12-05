for release, database in ((52, "MGI Symbol"), (52, "Havana gene"), (116, "MGI Symbol")):
    result = mouse.convert("ENSMUSG00000018925", from_release=52, to_release=release, to_database=database)
    print(release, database, "|", result.status, result.targets())

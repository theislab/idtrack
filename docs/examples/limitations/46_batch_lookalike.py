# A cynomolgus transcript id whose first letter is a Greek capital epsilon, with its version, alone and in a batch
# beside the same string without the version: in the batch it is that item's copy, so its note names the string
# without the version and the reading with a Latin initial is not offered. Both are not found.
written = "ΕNSMFAT00000071948"
alone = cynomolgus.convert(written + ".2")
batch = cynomolgus.convert_many([written, written + ".2"])[1]
for label, result in (("alone", alone), ("in a batch", batch)):
    print(label, result.status, [note.text for note in result.notes], [other.reason for other in result.other_readings])

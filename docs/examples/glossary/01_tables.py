from idtrack.results import CHANGES, NOTE_CODES, ROUTES, STATUSES

for status, meaning in STATUSES.items():
    print(f"{status:<16} {meaning}")
print(list(ROUTES), list(CHANGES))
print(NOTE_CODES["read_at_another_release"].tone, NOTE_CODES["read_at_another_release"].title)

import time

from idtrack.errors import SearchBudgetExceededError

# A clone name that Ensembl gave, at releases 52 and 53, to several genes of one cluster of small nucleolar RNA genes
# and gives to one gene since, asked without a release: with the default budget of search states, under which the
# search of its earlier meaning ends, and with a smaller one, under which it does not.
for budget in (mouse.search.budget_states, 200_000):
    started = time.perf_counter()
    result = mouse.convert("AC169674.5", budget_states=budget)
    seconds = time.perf_counter() - started
    listed = [(other.reason, other.releases, len(other.genes)) for other in result.other_readings]
    print(f"budget {budget:,} |", result.status, result.genes, "read at", result.read_at, f"| {seconds:.1f} s")
    print("    beside it (reason, releases, genes):", listed)
    print("    warnings:", [note.code for note in result.notes if note.tone == "warning"])

# The name of that cluster's family read at release 52, where the large search is the answer's own.
for budget in (mouse.search.budget_states, 1_000_000):
    started = time.perf_counter()
    try:
        result = mouse.convert("SNORD115", from_release=52, budget_states=budget)
        said = f"{result.status} of {len(result.genes)} genes"
    except SearchBudgetExceededError as error:
        said = f"{type(error).__name__}: {error}"
    print(f"budget {budget:,} |", said, f"| {time.perf_counter() - started:.1f} s")

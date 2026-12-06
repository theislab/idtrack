from collections import Counter

from idtrack import API

# The graphs of human, mouse, pig and the two macaques; the sizes below are counted on them.
graphs = {name: API.open(name) for name in ("human", "mouse", "pig", "rhesus", "cynomolgus")}
human, mouse, pig, rhesus, cynomolgus = graphs.values()
# The database of each organism's symbols of its naming committee.
committee = {"human": "HGNC Symbol", "mouse": "MGI Symbol", "pig": "VGNC Symbol", "rhesus": "VGNC Symbol",
             "cynomolgus": "VGNC Symbol"}


def gene_versions(api):
    """Every Ensembl gene id with its version that the graph holds."""
    for node in api.graph.nodes:
        if api.graph.node_type(node) == "ensembl_gene" and node.rsplit(".", 1)[1].isdigit():
            yield node


def last_releases(api):
    """Each stable gene id of the graph, with the last release at which a version of it is a gene."""
    last = {}
    for node in gene_versions(api):
        base = api.graph.base_id(node)
        last[base] = max(last.get(base, 0), max(api.graph.active_releases(node)))
    return last


def version_at(api, gene, release):
    """The version of a stable gene id that is a gene at the release."""
    return next(node for node in api.graph.versions_at(gene, release) if api.graph.is_active(node, release))


def names_at(api, release, databases, synonyms=False):
    """Each name that one of the databases attaches to a gene at the release, with the genes it names there."""
    named = {}
    for node in gene_versions(api):
        if api.graph.is_active(node, release):
            for match in api.names_of(node, release):
                if match.database in databases and match.synonym == synonyms:
                    named.setdefault(match.name, set()).add(node)
    return named


for name, api in graphs.items():
    print(name, api.describe().organism, api.releases()[0], "to", api.releases()[-1])

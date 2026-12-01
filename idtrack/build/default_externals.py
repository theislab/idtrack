#!/usr/bin/env python3

# Kemal Inecik
# k.inecik@gmail.com

"""Allowlists of the externals YAML files shipped in ``idtrack/default_config``.

A shipped ``<organism>_externals_modified.yml`` is the organism's template (made by
:py:meth:`idtrack.DatabaseManager.create_database_content` and
:py:meth:`idtrack.ExternalDatabases.create_template_yaml` over every release and form) with
``Include: true`` set for the ``(form, database, assembly)`` entries of the organism's allowlist below and of its
records, whose databases are marked ``Class: records``, by :py:func:`apply_allowlist`. Nothing else differs between
template and modified file. The lists follow one
conceptual set for every organism, with the species' own symbol databases:

* **gene**: clone-based, Havana and Vega names, RFAM with its labels (``RFAM label``, the names of the genes whose
  display name they are), miRBase with its labels (``miRBase label``, on miRNA genes only), UniProtKB gene names, the
  species' symbol source(s), and the ``synonym_id::`` forms of the identifier and symbol databases;
* **transcript**: CCDS with its labels (``CCDS label``, the versioned accessions), Havana transcripts and RefSeq
  mRNA / ncRNA (curated and predicted);
* **translation**: Havana translations, RefSeq peptides (curated and predicted) and UniProt (Swiss-Prot, TrEMBL);
* **every form**: NCBI's gene ids (``EntrezGene``) with their labels (``NCBI gene (formerly Entrezgene)``) and
  synonyms (:py:data:`NCBI_GENE`).

Beside them, the organism's **records** (:py:data:`DEFAULT_RECORDS`, entries of the class ``records``,
:py:data:`idtrack.build.externals.CLASSES`): the symbol committees' own record ids, the accessions of the rows whose
labels are the species' symbols (``HGNC``, ``MGI``, ``VGNC``, ``RGD``, ``ZFIN_ID``), on the gene form, and UniProt's
isoform accessions (``Uniprot_isoform``) on the translation form. Their accessions are nodes of the graph and rows of
its key tables, never links: no reading of an identifier follows them.

A list names a database by what it is; the graph reads it on every form and at every release at which Ensembl has it
(NCBI's gene ids on translations up to release 62 and on genes from 63, Rfam's and miRBase's accessions on
transcripts up to 62, MGI's symbols on translations up to 51), and with it every database of Ensembl whose links
continue it (RefSeq's mRNA accessions under ``RefSeq_dna`` up to release 63, the HGNC projections of the genes of
pig, the primates other than human and rabbit under ``HGNC_curated_gene`` and ``HGNC_automatic_gene`` up to 60), by
the continuity of their links (:py:meth:`idtrack.DatabaseManager.database_filing`). The species' symbol source is
what Ensembl names the genes by today. The names Ensembl gave the genes at a release, under whatever database it
filed them (UniProt's entry names, clone-based names), are in the graph whatever this list says: a gene's display
name at a release is a name of the gene at that release (:py:meth:`idtrack.DatabaseManager.create_external_db`).

Names that an organism's template does not contain are skipped. The tutorial External database configuration
(``docs/_notebooks/06_prepare_new_external_yaml.ipynb``) shows the same lists as editable dictionaries.
"""

import copy
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

# Allowlist type: {form: {database name: [assembly keys]}}
Allowlist = dict[str, dict[str, list[int]]]


#: NCBI's gene ids, their labels and their synonyms: listed on every form, since Ensembl attached them to translations
#: up to release 62 and to genes from 63 (the graph reads a selected database on every form in any case).
NCBI_GENE: tuple[str, ...] = (
    "EntrezGene",
    "NCBI gene (formerly Entrezgene)",
    "synonym_id::NCBI gene (formerly Entrezgene)",
)


def _allowlist(assemblies: Sequence[int], **forms: Iterable[str]) -> Allowlist:
    """Build ``{form: {database: assemblies}}`` with the same assemblies for every database, NCBI's on every form."""
    return {form: {db: list(assemblies) for db in (*databases, *NCBI_GENE)} for form, databases in forms.items()}


#: The allowlist of every organism whose externals YAML the package ships, by organism name (the keys of
#: :py:data:`idtrack.organisms.ORGANISM_TABLE`): ``{form: {database: [assembly keys]}}``, the ``(form, database,
#: assembly)`` entries that :py:func:`apply_allowlist` includes (``Include: true``) in the organism's template to make
#: its shipped ``<organism>_externals_modified.yml``. It says which external databases a graph built with the shipped
#: configuration reads, with the databases of Ensembl whose links continue each of them
#: (:py:meth:`idtrack.DatabaseManager.database_filing`); a copy of one is a start for an allowlist of your own.
DEFAULT_EXTERNALS: dict[str, Allowlist] = {
    # Human: HGNC symbols.
    "homo_sapiens": _allowlist(
        [36, 37, 38],
        gene=(
            "Clone_based_ensembl_gene",
            "Clone_based_vega_gene",
            "HGNC Symbol",
            "Havana gene",
            "RFAM",
            "RFAM label",
            "miRBase",
            "miRBase label",
            "UniProtKB Gene Name",
            "Vega gene",
            "Vega_gene",
            "synonym_id::HGNC Symbol",
            "synonym_id::UniProtKB Gene Name",
        ),
        transcript=(
            "CCDS",
            "CCDS label",
            "Havana transcript",
            "RefSeq_mRNA",
            "RefSeq_mRNA_predicted",
            "RefSeq_ncRNA",
            "RefSeq_ncRNA_predicted",
        ),
        translation=(
            "Havana translation",
            "RefSeq_peptide",
            "RefSeq_peptide_predicted",
            "Uniprot/SPTREMBL",
            "Uniprot/SWISSPROT",
        ),
    ),
    # Mouse: MGI symbols.
    "mus_musculus": _allowlist(
        [37, 38, 39],
        gene=(
            "Clone_based_ensembl_gene",
            "Clone_based_vega_gene",
            "MGI Symbol",
            "Havana gene",
            "RFAM",
            "RFAM label",
            "miRBase",
            "miRBase label",
            "UniProtKB Gene Name",
            "Vega gene",
            "Vega_gene",
            "synonym_id::MGI Symbol",
            "synonym_id::UniProtKB Gene Name",
        ),
        transcript=(
            "CCDS",
            "CCDS label",
            "Havana transcript",
            "RefSeq_mRNA",
            "RefSeq_mRNA_predicted",
            "RefSeq_ncRNA",
            "RefSeq_ncRNA_predicted",
        ),
        translation=(
            "Havana translation",
            "RefSeq_peptide",
            "RefSeq_peptide_predicted",
            "Uniprot/SPTREMBL",
            "Uniprot/SWISSPROT",
        ),
    ),
    # Pig: HGNC symbols on Sscrofa10.2, VGNC symbols on Sscrofa11.1.
    "sus_scrofa": _allowlist(
        [9, 102, 111],
        gene=(
            "Clone_based_ensembl_gene",
            "Clone_based_vega_gene",
            "HGNC Symbol",
            "VGNC Symbol",
            "Havana gene",
            "RFAM",
            "RFAM label",
            "miRBase",
            "miRBase label",
            "UniProtKB Gene Name",
            "synonym_id::HGNC Symbol",
            "synonym_id::UniProtKB Gene Name",
        ),
        transcript=(
            "Havana transcript",
            "RefSeq_mRNA",
            "RefSeq_mRNA_predicted",
            "RefSeq_ncRNA",
            "RefSeq_ncRNA_predicted",
        ),
        translation=(
            "RefSeq_peptide",
            "RefSeq_peptide_predicted",
            "Uniprot/SPTREMBL",
            "Uniprot/SWISSPROT",
        ),
    ),
    # Rhesus macaque: HGNC symbols on MMUL_1 and Mmul_8.0.1, VGNC symbols on Mmul_10. Names a release does not
    # have (e.g. CCDS, Vega) are skipped when the allowlist is applied.
    "macaca_mulatta": _allowlist(
        [1, 801, 10],
        gene=(
            "Clone_based_ensembl_gene",
            "Clone_based_vega_gene",
            "HGNC Symbol",
            "VGNC Symbol",
            "Havana gene",
            "RFAM",
            "RFAM label",
            "miRBase",
            "miRBase label",
            "UniProtKB Gene Name",
            "Vega gene",
            "Vega_gene",
            "synonym_id::HGNC Symbol",
            "synonym_id::VGNC Symbol",
            "synonym_id::UniProtKB Gene Name",
        ),
        transcript=(
            "CCDS",
            "CCDS label",
            "Havana transcript",
            "RefSeq_mRNA",
            "RefSeq_mRNA_predicted",
            "RefSeq_ncRNA",
            "RefSeq_ncRNA_predicted",
        ),
        translation=(
            "Havana translation",
            "RefSeq_peptide",
            "RefSeq_peptide_predicted",
            "Uniprot/SPTREMBL",
            "Uniprot/SWISSPROT",
        ),
    ),
    # Cynomolgus macaque: HGNC symbols on 5.0, VGNC (and few HGNC) symbols on 6.0.
    "macaca_fascicularis": _allowlist(
        [5, 6],
        gene=(
            "Clone_based_ensembl_gene",
            "Clone_based_vega_gene",
            "HGNC Symbol",
            "VGNC Symbol",
            "Havana gene",
            "RFAM",
            "RFAM label",
            "miRBase",
            "miRBase label",
            "UniProtKB Gene Name",
            "Vega gene",
            "Vega_gene",
            "synonym_id::HGNC Symbol",
            "synonym_id::VGNC Symbol",
            "synonym_id::UniProtKB Gene Name",
        ),
        transcript=(
            "CCDS",
            "CCDS label",
            "Havana transcript",
            "RefSeq_mRNA",
            "RefSeq_mRNA_predicted",
            "RefSeq_ncRNA",
            "RefSeq_ncRNA_predicted",
        ),
        translation=(
            "Havana translation",
            "RefSeq_peptide",
            "RefSeq_peptide_predicted",
            "Uniprot/SPTREMBL",
            "Uniprot/SWISSPROT",
        ),
    ),
    # Rat: RGD symbols.
    "rattus_norvegicus": _allowlist(
        [34, 5, 6, 72, 1],
        gene=(
            "Clone_based_ensembl_gene",
            "Clone_based_vega_gene",
            "RGD Symbol",
            "Havana gene",
            "RFAM",
            "RFAM label",
            "miRBase",
            "miRBase label",
            "UniProtKB Gene Name",
            "Vega gene",
            "Vega_gene",
            "synonym_id::RGD Symbol",
            "synonym_id::UniProtKB Gene Name",
        ),
        transcript=(
            "CCDS",
            "CCDS label",
            "Havana transcript",
            "RefSeq_mRNA",
            "RefSeq_mRNA_predicted",
            "RefSeq_ncRNA",
            "RefSeq_ncRNA_predicted",
        ),
        translation=(
            "Havana translation",
            "RefSeq_peptide",
            "RefSeq_peptide_predicted",
            "Uniprot/SPTREMBL",
            "Uniprot/SWISSPROT",
        ),
    ),
    # Zebrafish: ZFIN symbols (the labels of ZFIN_ID, whose accessions are ZFIN's gene ids).
    "danio_rerio": _allowlist(
        [7, 8, 9, 10, 11],
        gene=(
            "Clone_based_ensembl_gene",
            "Clone_based_vega_gene",
            "ZFIN",
            "Havana gene",
            "RFAM",
            "RFAM label",
            "miRBase",
            "miRBase label",
            "UniProtKB Gene Name",
            "Vega gene",
            "Vega_gene",
            "synonym_id::ZFIN",
            "synonym_id::UniProtKB Gene Name",
        ),
        transcript=(
            "CCDS",
            "CCDS label",
            "Havana transcript",
            "RefSeq_mRNA",
            "RefSeq_mRNA_predicted",
            "RefSeq_ncRNA",
            "RefSeq_ncRNA_predicted",
        ),
        translation=(
            "Havana translation",
            "RefSeq_peptide",
            "RefSeq_peptide_predicted",
            "Uniprot/SPTREMBL",
            "Uniprot/SWISSPROT",
        ),
    ),
    # Common marmoset: VGNC and HGNC symbols.
    "callithrix_jacchus": _allowlist(
        [3, 321, 275486, 1],
        gene=(
            "Clone_based_ensembl_gene",
            "Clone_based_vega_gene",
            "HGNC Symbol",
            "VGNC Symbol",
            "Havana gene",
            "RFAM",
            "RFAM label",
            "miRBase",
            "miRBase label",
            "UniProtKB Gene Name",
            "Vega gene",
            "Vega_gene",
            "synonym_id::HGNC Symbol",
            "synonym_id::VGNC Symbol",
            "synonym_id::UniProtKB Gene Name",
        ),
        transcript=(
            "CCDS",
            "CCDS label",
            "Havana transcript",
            "RefSeq_mRNA",
            "RefSeq_mRNA_predicted",
            "RefSeq_ncRNA",
            "RefSeq_ncRNA_predicted",
        ),
        translation=(
            "Havana translation",
            "RefSeq_peptide",
            "RefSeq_peptide_predicted",
            "Uniprot/SPTREMBL",
            "Uniprot/SWISSPROT",
        ),
    ),
    # Chimpanzee: VGNC and HGNC symbols.
    "pan_troglodytes": _allowlist(
        [21, 214, 3],
        gene=(
            "Clone_based_ensembl_gene",
            "Clone_based_vega_gene",
            "HGNC Symbol",
            "VGNC Symbol",
            "Havana gene",
            "RFAM",
            "RFAM label",
            "miRBase",
            "miRBase label",
            "UniProtKB Gene Name",
            "Vega gene",
            "Vega_gene",
            "synonym_id::HGNC Symbol",
            "synonym_id::VGNC Symbol",
            "synonym_id::UniProtKB Gene Name",
        ),
        transcript=(
            "CCDS",
            "CCDS label",
            "Havana transcript",
            "RefSeq_mRNA",
            "RefSeq_mRNA_predicted",
            "RefSeq_ncRNA",
            "RefSeq_ncRNA_predicted",
        ),
        translation=(
            "Havana translation",
            "RefSeq_peptide",
            "RefSeq_peptide_predicted",
            "Uniprot/SPTREMBL",
            "Uniprot/SWISSPROT",
        ),
    ),
    # Gorilla: HGNC symbols (Ensembl gives gorilla genes no VGNC symbols).
    "gorilla_gorilla": _allowlist(
        [1, 3, 31, 4],
        gene=(
            "Clone_based_ensembl_gene",
            "Clone_based_vega_gene",
            "HGNC Symbol",
            "Havana gene",
            "RFAM",
            "RFAM label",
            "miRBase",
            "miRBase label",
            "UniProtKB Gene Name",
            "Vega gene",
            "Vega_gene",
            "synonym_id::HGNC Symbol",
            "synonym_id::UniProtKB Gene Name",
        ),
        transcript=(
            "CCDS",
            "CCDS label",
            "Havana transcript",
            "RefSeq_mRNA",
            "RefSeq_mRNA_predicted",
            "RefSeq_ncRNA",
            "RefSeq_ncRNA_predicted",
        ),
        translation=(
            "Havana translation",
            "RefSeq_peptide",
            "RefSeq_peptide_predicted",
            "Uniprot/SPTREMBL",
            "Uniprot/SWISSPROT",
        ),
    ),
    # Rabbit: HGNC symbols (Ensembl gives rabbit genes no VGNC symbols).
    "oryctolagus_cuniculus": _allowlist(
        [1, 257, 2],
        gene=(
            "Clone_based_ensembl_gene",
            "Clone_based_vega_gene",
            "HGNC Symbol",
            "Havana gene",
            "RFAM",
            "RFAM label",
            "miRBase",
            "miRBase label",
            "UniProtKB Gene Name",
            "Vega gene",
            "Vega_gene",
            "synonym_id::HGNC Symbol",
            "synonym_id::UniProtKB Gene Name",
        ),
        transcript=(
            "CCDS",
            "CCDS label",
            "Havana transcript",
            "RefSeq_mRNA",
            "RefSeq_mRNA_predicted",
            "RefSeq_ncRNA",
            "RefSeq_ncRNA_predicted",
        ),
        translation=(
            "Havana translation",
            "RefSeq_peptide",
            "RefSeq_peptide_predicted",
            "Uniprot/SPTREMBL",
            "Uniprot/SWISSPROT",
        ),
    ),
    # Grey mouse lemur: VGNC and HGNC symbols.
    "microcebus_murinus": _allowlist(
        [1, 20, 3],
        gene=(
            "Clone_based_ensembl_gene",
            "Clone_based_vega_gene",
            "HGNC Symbol",
            "VGNC Symbol",
            "Havana gene",
            "RFAM",
            "RFAM label",
            "miRBase",
            "miRBase label",
            "UniProtKB Gene Name",
            "Vega gene",
            "Vega_gene",
            "synonym_id::HGNC Symbol",
            "synonym_id::VGNC Symbol",
            "synonym_id::UniProtKB Gene Name",
        ),
        transcript=(
            "CCDS",
            "CCDS label",
            "Havana transcript",
            "RefSeq_mRNA",
            "RefSeq_mRNA_predicted",
            "RefSeq_ncRNA",
            "RefSeq_ncRNA_predicted",
        ),
        translation=(
            "Havana translation",
            "RefSeq_peptide",
            "RefSeq_peptide_predicted",
            "Uniprot/SPTREMBL",
            "Uniprot/SWISSPROT",
        ),
    ),
}


def _records(assemblies: Sequence[int], committees: Sequence[str]) -> Allowlist:
    """Build the records of an organism: the committees' record ids on genes, UniProt's isoforms on translations."""
    return {"gene": {db: list(assemblies) for db in committees}, "translation": {"Uniprot_isoform": list(assemblies)}}


#: The databases each organism's shipped YAML selects as records (``Class: records``), by organism name: ``{form:
#: {database: [assembly keys]}}``, applied with the allowlist (:py:func:`apply_allowlist`).
DEFAULT_RECORDS: dict[str, Allowlist] = {
    "homo_sapiens": _records([36, 37, 38], ["HGNC"]),
    "mus_musculus": _records([37, 38, 39], ["MGI"]),
    "sus_scrofa": _records([9, 102, 111], ["HGNC", "VGNC"]),
    "macaca_mulatta": _records([1, 801, 10], ["HGNC", "VGNC"]),
    "macaca_fascicularis": _records([5, 6], ["HGNC", "VGNC"]),
    "rattus_norvegicus": _records([34, 5, 6, 72, 1], ["RGD"]),
    "danio_rerio": _records([7, 8, 9, 10, 11], ["ZFIN_ID"]),
    "callithrix_jacchus": _records([3, 321, 275486, 1], ["HGNC", "VGNC"]),
    "pan_troglodytes": _records([21, 214, 3], ["HGNC", "VGNC"]),
    "gorilla_gorilla": _records([1, 3, 31, 4], ["HGNC"]),
    "oryctolagus_cuniculus": _records([1, 257, 2], ["HGNC"]),
    "microcebus_murinus": _records([1, 20, 3], ["HGNC", "VGNC"]),
}


def apply_allowlist(
    template: Mapping[str, Any],
    organism: str,
    allowlist: Mapping[str, Mapping[str, Sequence[int]]],
    records: Mapping[str, Mapping[str, Sequence[int]]] | None = None,
) -> tuple[dict[str, Any], int, list[tuple[str, str]]]:
    """Return a copy of an externals template with ``Include: true`` for the allowlisted entries.

    The entries of ``records`` are switched on as well, and their databases marked ``Class: records``
    (:py:data:`idtrack.build.externals.CLASSES`).

    Args:
        template: Parsed ``<organism>_externals_template.yml`` (``{organism: {form: {database: {...}}}}``).
        organism: Organism whose section is edited.
        allowlist: ``{form: {database: [assembly keys]}}`` (e.g. ``DEFAULT_EXTERNALS[organism]``).
        records: The same of the databases selected as records; ``None``, the organism's
            (:py:data:`DEFAULT_RECORDS`, none for an organism it does not list); ``{}``, none.

    Returns:
        tuple[dict, int, list[tuple[str, str]]]: The modified copy, the number of ``(form, database, assembly)``
        entries switched on, and the allowlisted ``(form, database)`` pairs that the template does not contain.

    Raises:
        KeyError: If the template has no section for *organism*.
    """
    modified = copy.deepcopy(dict(template))
    section = modified[organism]
    enabled = 0
    absent: list[tuple[str, str]] = []
    if records is None:
        records = DEFAULT_RECORDS.get(organism, {})
    lists = [(allowlist, False), (records, True)]
    for found, as_records in lists:
        for form, databases in found.items():
            for db_name, assemblies in databases.items():
                entry = (section.get(form) or {}).get(db_name)
                if entry is None:
                    absent.append((form, db_name))
                    continue
                if as_records:
                    entry["Class"] = "records"
                for assembly in assemblies:
                    item = entry["Assembly"].get(str(assembly))
                    if item is not None:
                        item["Include"] = True
                        enabled += 1
    return modified, enabled, absent

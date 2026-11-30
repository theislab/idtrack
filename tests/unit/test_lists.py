"""Reading the gene lists people have (:py:mod:`idtrack.lists`): one small file of each form, written here.

Each test names the plausible wrong reading it fails under. No graph is needed.
"""

from __future__ import annotations

import gzip
import zipfile

import h5py
import numpy as np
import pandas as pd
import pytest

import idtrack
from idtrack.errors import ArgumentTypeError, InvalidArgumentError
from idtrack.lists import is_ensembl_id, read_gene_list
from idtrack.results import GeneList

IDS = ["ENSG00000243485", "ENSG00000237613", "ENSG00000186092", "ENSG00000238009"]
NAMES = ["MIR1302-2HG", "FAM138A", "OR4F5", "AL627309.1"]


def write(path, text: str, *, compress: bool = False, encoding: str = "utf-8"):
    """Write a file of text (gzip-compressed with *compress*) and return its path."""
    data = text.encode(encoding)
    path.write_bytes(gzip.compress(data) if compress else data)
    return path


def tenx_v3(rows=None) -> str:
    """Return the text of a 10x feature file of Cell Ranger 3 (id, name, type), by default of the four genes."""
    rows = rows or [(i, n, "Gene Expression") for i, n in zip(IDS, NAMES)]
    return "".join("\t".join(row) + "\n" for row in rows)


def test_a_tabbed_10x_file_is_read_as_its_columns_never_as_one_identifier_per_line(tmp_path):
    """Cell Ranger 1's genes.tsv: ids first, names beside them. Fails if a line with a tab is one identifier."""
    genes = read_gene_list(write(tmp_path / "genes.tsv", "".join(f"{i}\t{n}\n" for i, n in zip(IDS, NAMES))))
    assert isinstance(genes, GeneList) and genes.kind == "10x_features" and len(genes) == 4
    assert genes.identifiers == tuple(IDS) and genes.ids == tuple(IDS) and genes.symbols == tuple(NAMES)
    assert genes.columns == ("1", "2") and genes.set_apart == () and genes.counts is None
    assert "Ensembl ids in column '1' (4 of 4)" in genes.source and "names in column '2'" in genes.source


def test_gzip_is_known_by_its_bytes_and_other_feature_types_are_kept_apart(tmp_path):
    """A gzip file without the .gz name; antibody rows are set apart with their type.

    Fails if read by its name or if an antibody is read as a gene.
    """
    rows = [(i, n, "Gene Expression") for i, n in zip(IDS, NAMES)] + [("CD3_TotalSeqB", "CD3", "Antibody Capture")]
    genes = read_gene_list(write(tmp_path / "features.tsv", tenx_v3(rows), compress=True))
    assert genes.kind == "10x_features" and genes.identifiers == tuple(IDS)
    assert genes.set_apart == (("CD3_TotalSeqB", "10x feature type 'Antibody Capture'"),)
    assert "(gzip)" in genes.source and "1 rows set apart" in genes.source


def test_a_matrix_folder_gives_each_feature_its_counts_summed_over_cells(tmp_path):
    """A 10x folder of Cell Ranger 3: the counts of the kept features, in order.

    Fails if the counts of a feature set apart are given to a gene, or if the matrix's rows are read as columns.
    """
    folder = tmp_path / "filtered_feature_bc_matrix"
    folder.mkdir()
    rows = [(IDS[0], NAMES[0], "Gene Expression"), ("CD3_TotalSeqB", "CD3", "Antibody Capture")]
    rows += [(i, n, "Gene Expression") for i, n in zip(IDS[1:], NAMES[1:])]
    write(folder / "features.tsv.gz", tenx_v3(rows), compress=True)
    matrix = "%%MatrixMarket matrix coordinate integer general\n%comment\n5 3 5\n1 1 2\n1 3 3\n2 2 7\n5 1 1\n5 2 4\n"
    write(folder / "matrix.mtx.gz", matrix, compress=True)
    genes = read_gene_list(folder)
    assert genes.kind == "matrix_folder" and genes.identifiers == tuple(IDS)
    assert genes.counts == (5.0, 0.0, 0.0, 5.0) and genes.set_apart[0][0] == "CD3_TotalSeqB"
    (folder / "matrix.mtx.gz").unlink()
    with pytest.raises(InvalidArgumentError, match="no matrix"):
        read_gene_list(folder)


def test_a_csv_with_a_header_finds_its_column_of_ids_and_of_names(tmp_path):
    """A table with a title row, quotes, and a column of numbers.

    Fails if the header is read as a gene, or if the numbers are taken for names.
    """
    text = 'gene_id,"Gene name",count\n' + "".join(
        f"{i},{n!r},{k}\n".replace("'", '"') for k, (i, n) in enumerate(zip(IDS, NAMES))
    )
    genes = read_gene_list(write(tmp_path / "table.csv", text))
    assert genes.kind == "table" and genes.columns == ("gene_id", "Gene name", "count")
    assert genes.ids == tuple(IDS) and genes.symbols == tuple(NAMES) and genes.identifiers == tuple(IDS)
    assert "comma" in genes.source and "a header" in genes.source


def test_column_names_the_column_to_read_by_title_or_position(tmp_path):
    """Fails if `column` is ignored, if positions count from 0, or if an unknown column is silently ignored."""
    text = "id\tname\n" + "".join(f"{i}.5\t{n}\n" for i, n in zip(IDS, NAMES))
    path = write(tmp_path / "versioned.tsv", text)
    assert read_gene_list(path).identifiers == tuple(f"{i}.5" for i in IDS)  # versions kept as written
    assert read_gene_list(path, column="name").identifiers == tuple(NAMES)
    assert read_gene_list(path, column=2).identifiers == tuple(NAMES) == read_gene_list(path, column="2").identifiers
    with pytest.raises(InvalidArgumentError, match="is not a column of the list") as refused:
        read_gene_list(path, column="symbol")
    assert refused.value.allowed == ("id", "name")
    with pytest.raises(ArgumentTypeError):
        read_gene_list(path, column=True)


def test_a_plain_list_and_its_title(tmp_path):
    """One identifier per line; a title with a space is a header, a one-word title only with header=True.

    Fails if a name is taken for a title or a title for a name.
    """
    plain = read_gene_list(write(tmp_path / "list.txt", "TP53\nBRCA1\n\nEGFR\n"))
    assert plain.kind == "plain" and plain.identifiers == ("TP53", "BRCA1", "EGFR") and plain.columns == ()
    assert plain.symbols == ("TP53", "BRCA1", "EGFR") and plain.ids is None
    titled = read_gene_list(write(tmp_path / "titled.txt", "Gene name\nTP53\nBRCA1\n"))
    assert titled.identifiers == ("TP53", "BRCA1") and titled.columns == ("Gene name",)
    word = write(tmp_path / "word.txt", "gene\nTP53\nBRCA1\n")
    assert read_gene_list(word).identifiers == ("gene", "TP53", "BRCA1")
    assert read_gene_list(word, header=True).identifiers == ("TP53", "BRCA1")
    ids = read_gene_list(write(tmp_path / "ids.txt", "".join(f"{i}\n" for i in IDS)))
    assert ids.ids == tuple(IDS) and ids.symbols is None


def test_comment_lines_before_a_table_are_skipped(tmp_path):
    """A provenance header of comment lines (as IDTrack's own tables carry). Fails if a comment is an identifier."""
    genes = read_gene_list(write(tmp_path / "commented.tsv", "# idtrack 0.2.0\n# graph x\nTP53\nBRCA1\n"))
    assert genes.identifiers == ("TP53", "BRCA1") and "2 comment lines skipped" in genes.source


def test_a_gmt_file_gives_its_genes_once_each_in_order(tmp_path):
    """Gene sets: a name, a description, genes. Fails if a set's name or description is read as a gene."""
    text = "SET_A\thttp://x\tTP53\tBRCA1\tEGFR\nSET_B\tna\tEGFR\tKRAS\n"
    genes = read_gene_list(write(tmp_path / "sets.gmt", text))
    assert genes.identifiers == ("TP53", "BRCA1", "EGFR", "KRAS") and "a GMT file of 2 gene sets" in genes.source
    unnamed = read_gene_list(write(tmp_path / "sets.txt", text))  # known by its form without the name
    assert unnamed.identifiers == genes.identifiers
    with pytest.raises(InvalidArgumentError, match="GMT"):
        read_gene_list(tmp_path / "sets.gmt", column=1)


def test_a_geo_series_matrix_gives_its_row_names(tmp_path):
    """Fails if the metadata lines or the title row are read as identifiers."""
    text = (
        '!Series_title\t"A study"\n!Series_geo_accession\t"GSE1"\n!series_matrix_table_begin\n'
        '"ID_REF"\t"GSM1"\t"GSM2"\n"ENSG00000243485"\t1\t2\n"ENSG00000237613"\t3\t4\n!series_matrix_table_end\n'
    )
    genes = read_gene_list(write(tmp_path / "GSE1_series_matrix.txt.gz", text, compress=True))
    assert genes.identifiers == tuple(IDS[:2]) and genes.columns == ("ID_REF",)
    assert "a GEO series matrix" in genes.source
    empty = '!Series_title\t"A study"\n!series_matrix_table_begin\n"ID_REF"\t"GSM1"\n!series_matrix_table_end\n'
    with pytest.raises(InvalidArgumentError, match="supplementary"):
        read_gene_list(write(tmp_path / "GSE2_series_matrix.txt", empty))


def _string_array(group, name, values):
    group.create_dataset(name, data=np.array(values, dtype=object), dtype=h5py.string_dtype())
    group[name].attrs["encoding-type"] = "string-array"


def test_an_anndata_var_is_read_with_h5py_its_index_and_text_columns(tmp_path):
    """The index (names) and a categorical column of ids.

    Fails if a categorical's codes are read as values, or the matrix is touched.
    """
    path = tmp_path / "data.h5ad"
    with h5py.File(path, "w") as handle:
        var = handle.create_group("var")
        var.attrs["_index"] = "_index"
        var.attrs["column-order"] = np.array(["gene_ids", "n_cells"], dtype=object)
        _string_array(var, "_index", NAMES)
        ids_ = var.create_group("gene_ids")
        ids_.attrs["encoding-type"] = "categorical"
        _string_array(ids_, "categories", sorted(IDS))
        ids_.create_dataset("codes", data=np.array([sorted(IDS).index(i) for i in IDS], dtype=np.int8))
        var.create_dataset("n_cells", data=np.arange(4))
    genes = read_gene_list(path)
    assert genes.kind == "h5ad" and genes.columns == ("_index", "gene_ids")
    assert genes.ids == tuple(IDS) and genes.symbols == tuple(NAMES) and genes.identifiers == tuple(IDS)
    assert read_gene_list(path, column="_index").identifiers == tuple(NAMES)


def test_a_10x_hdf5_matrix_gives_features_and_counts(tmp_path):
    """Cell Ranger 3's matrix/features and Cell Ranger 2's genome group. Fails if counts are summed by cell."""
    path = tmp_path / "v3.h5"
    with h5py.File(path, "w") as handle:
        matrix = handle.create_group("matrix")
        features = matrix.create_group("features")
        features["id"] = np.array([i.encode() for i in IDS[:2]] + [b"CD3_TotalSeqB"])
        features["name"] = np.array([n.encode() for n in NAMES[:2]] + [b"CD3"])
        features["feature_type"] = np.array([b"Gene Expression", b"Gene Expression", b"Antibody Capture"])
        matrix["data"] = np.array([1, 2, 3, 4])
        matrix["indices"] = np.array([0, 0, 1, 2])
        matrix["indptr"] = np.array([0, 2, 4])
    genes = read_gene_list(path)
    assert genes.kind == "10x_h5" and genes.identifiers == tuple(IDS[:2]) and genes.counts == (3.0, 3.0)
    assert genes.set_apart == (("CD3_TotalSeqB", "10x feature type 'Antibody Capture'"),)
    old = tmp_path / "v2.h5"
    with h5py.File(old, "w") as handle:
        group = handle.create_group("hg19")
        group["genes"] = np.array([i.encode() for i in IDS[:2]])
        group["gene_names"] = np.array([n.encode() for n in NAMES[:2]])
        group["data"] = np.array([5, 6])
        group["indices"] = np.array([1, 1])
    genes = read_gene_list(old)
    assert genes.identifiers == tuple(IDS[:2]) and genes.counts == (0.0, 11.0) and "genome hg19" in genes.source


def test_tables_in_memory(tmp_path):
    """A DataFrame with an index of names, a Series, a list with a missing value.

    Fails if the index is dropped, or a missing value becomes the string 'nan'.
    """
    frame = pd.DataFrame({"gene_ids": IDS, "n": [1, 2, 3, 4]}, index=pd.Index(NAMES, name="symbol"))
    genes = read_gene_list(frame)
    assert genes.kind == "frame" and genes.columns == ("symbol", "gene_ids") and genes.ids == tuple(IDS)
    assert genes.symbols == tuple(NAMES)
    assert read_gene_list(pd.Series(NAMES, name="genes")).identifiers == tuple(NAMES)
    listed = read_gene_list(["TP53", None, "EGFR"])
    assert listed.kind == "sequence" and listed.identifiers == ("TP53", "EGFR")
    assert listed.set_apart == (("", "no identifier in the column read"),) and "1 of them not strings" in listed.source
    with pytest.raises(ArgumentTypeError, match="sequence of strings"):
        read_gene_list(42)


def test_files_that_hold_no_list_are_refused_with_the_reason(tmp_path):
    """Fails if a missing path, a spreadsheet, a compressed HDF5 file or an empty file gives an empty list."""
    with pytest.raises(InvalidArgumentError, match="There is no file or folder"):
        read_gene_list(tmp_path / "missing.tsv")
    with zipfile.ZipFile(tmp_path / "sheet.xlsx", "w") as archive:
        archive.writestr("xl/workbook.xml", "<workbook/>")
    with pytest.raises(InvalidArgumentError, match="save the sheet as a CSV"):
        read_gene_list(tmp_path / "sheet.xlsx")
    with h5py.File(tmp_path / "x.h5ad", "w") as handle:
        handle.create_group("var")
    (tmp_path / "x.h5ad.gz").write_bytes(gzip.compress((tmp_path / "x.h5ad").read_bytes()))
    with pytest.raises(InvalidArgumentError, match="decompress it first"):
        read_gene_list(tmp_path / "x.h5ad.gz")
    with pytest.raises(InvalidArgumentError, match="holds no line"):
        read_gene_list(write(tmp_path / "empty.txt", "\n\n"))
    with h5py.File(tmp_path / "other.h5", "w") as handle:
        handle.create_group("something")
    with pytest.raises(InvalidArgumentError, match="neither an AnnData file"):
        read_gene_list(tmp_path / "other.h5")


def test_a_latin_1_file_is_read_and_said_so(tmp_path):
    """Fails if a file that is not UTF-8 raises."""
    genes = read_gene_list(write(tmp_path / "latin.txt", "TP53\nCAFÉ1\n", encoding="latin-1"))
    assert genes.identifiers == ("TP53", "CAFÉ1") and "Latin-1" in genes.source


def test_the_ensembl_form_and_the_export():
    """Fails if a version or GENCODE's Y copy hides an Ensembl id, or a name is taken for one."""
    assert is_ensembl_id("ENSG00000141510") and is_ensembl_id("ENSMUSG00000059552.13")
    assert is_ensembl_id("ENSG00000002586.20_PAR_Y") and is_ensembl_id("LRG_321")
    assert not is_ensembl_id("TP53") and not is_ensembl_id("ENSG0001")
    assert idtrack.read_gene_list is read_gene_list and "read_gene_list" in idtrack.__all__


def test_a_reference_of_several_genomes_is_read_without_the_genomes_names(tmp_path):
    """Cell Ranger writes `mm10___ENSMUSG…` and `mm10___Xkr4` for a reference of several genomes.

    Fails if the prefixed ids are taken for names, or the names keep the genome's name.
    """
    text = "mm10___ENSMUSG00000051951\tmm10___Xkr4\tGene Expression\nGRCh38_ENSG00000243485\tGRCh38_MIR1302-2HG\tGene Expression\n"
    genes = read_gene_list(write(tmp_path / "features.tsv", text))
    assert genes.ids == ("ENSMUSG00000051951", "ENSG00000243485") and genes.symbols == ("Xkr4", "MIR1302-2HG")
    assert "genome prefixes removed: 'mm10___' (1 rows), 'GRCh38_' (1 rows)" in genes.source
    plain = read_gene_list(write(tmp_path / "names.txt", "IGHV1_2\nMT_CO1\n"))
    assert plain.identifiers == ("IGHV1_2", "MT_CO1")


def test_a_file_of_bytes_no_text_holds_is_refused(tmp_path):
    """A deposit's file of zeros under a text file's name.

    Fails if it is read as one identifier made of NUL characters.
    """
    (tmp_path / "features.tsv.gz").write_bytes(b"\x00" * 400)
    with pytest.raises(InvalidArgumentError, match="no text file"):
        read_gene_list(tmp_path / "features.tsv.gz")


def test_r_write_table_and_a_reference_of_two_annotations(tmp_path):
    """R's write.table (quoted fields, spaces, a header without the row names' title); two genomes, one not Ensembl's.

    Fails if a quoted line is one identifier, if the header is misplaced, or if the 10x columns are chosen by form.
    """
    r_table = read_gene_list(write(tmp_path / "genes.txt", '"x"\n"1" "AL627309.1"\n"2" "CICP27"\n'))
    assert r_table.identifiers == ("AL627309.1", "CICP27") and r_table.columns == ("1", "x")
    rows = [(f"GRCh38_{i}", f"GRCh38_{n}", "Gene Expression") for i, n in zip(IDS, NAMES)]
    rows += [(f"TGA4___TGME49_{k}", f"TGA4___GRA{k}", "Gene Expression") for k in range(5)]
    genes = read_gene_list(write(tmp_path / "features.tsv", tenx_v3(rows)))
    assert genes.ids[:4] == tuple(IDS) and genes.symbols[:4] == tuple(NAMES) and genes.ids[4] == "TGA4___TGME49_0"

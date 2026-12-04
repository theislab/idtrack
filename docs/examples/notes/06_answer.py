note_table(
    [
        ('tie', 'api.convert("MLL2")', None),
        ('name_now_another_gene', 'api.convert("CAST")', None),
        ('name_elsewhere', 'api.convert("HLA-DRB3", from_release=70, to_release=70, to_database="HGNC Symbol")', None),
        ('split', 'api.convert("HIST1H4A", from_release=75)', None),
        ('merged', 'api.convert("DHRS3", from_release=75)', None),
        ('replaced', 'api.convert("ENSG00000161570", from_release=75)', None),
        ('renamed', 'api.convert("GNB2L1", from_release=75)', None),
        ('outside_reference', 'api.convert("ENSG00000204513")', None),
        ('answer_gene_without_id', 'api.convert("ENSG00000240466", from_release=57, to_release=105, to_database="HGNC Symbol")', None),
        ('listed_as_copy', 'api.convert("LRG_7_g1")', None),
    ]
)

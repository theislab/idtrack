idtrack harmonize human study_a.h5ad study_b.h5ad --out merged.h5ad --from-release study_a=93 --take-transcript-holder --report report.tsv --counts X --cache harmonization
grep -v "^#" report.tsv

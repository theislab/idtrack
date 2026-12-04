idtrack convert human -f pbmc_1k_v3_features.tsv.gz --to-database "HGNC Symbol" -o pbmc1k.tsv
grep -v '^#' pbmc1k.tsv | head -3
grep -v '^#' pbmc1k.tsv | tail -n +2 | cut -f5 | sort | uniq -c

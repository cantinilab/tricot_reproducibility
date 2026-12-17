#!/usr/bin/env python3
"""Prepare the representative human TSS table used by the ReMap analysis.

The script downloads the GENCODE v50 GRCh38 annotation and retains transcripts
tagged as ``Ensembl_canonical`` on chromosomes 1–22, X, or Y. GTF coordinates
are converted to a one-base, zero-based BED interval at the transcription start
site. Ensembl version suffixes are removed to match the gene IDs stored in the
B-cell AnnData object.

Some genes have more than one canonical transcript with different TSSs. Those
genes are excluded so every retained gene maps to exactly one genomic window.
All GENCODE gene types are retained. The output columns are chromosome, TSS,
end, gene ID, gene name, strand, transcript ID, and gene type. The large source
GTF is deleted after the compressed table is written.
"""

import gzip
import re
import urllib.request
from pathlib import Path


RELEASE = 50
URL = (
    "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/"
    f"release_{RELEASE}/gencode.v{RELEASE}.annotation.gtf.gz"
)
DATA_DIR = Path(__file__).resolve().parent / "data"
GTF = DATA_DIR / f"gencode.v{RELEASE}.annotation.gtf.gz"
TSS = DATA_DIR / f"gencode.v{RELEASE}.representative_tss.bed.gz"
CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}
ATTRIBUTE = re.compile(r'(\S+) "([^"]*)"')


def main():
    if TSS.exists():
        print(TSS)
        return

    DATA_DIR.mkdir(exist_ok=True)
    urllib.request.urlretrieve(URL, GTF)

    # Collect distinct canonical transcript/TSS records for each versionless gene ID.
    by_gene = {}
    with gzip.open(GTF, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            chrom, _, feature, start, end, _, strand, _, attributes = line.rstrip().split("\t")
            if feature != "transcript" or chrom not in CHROMS:
                continue
            if 'tag "Ensembl_canonical"' not in attributes:
                continue

            meta = dict(ATTRIBUTE.findall(attributes))
            gene_id = meta["gene_id"].split(".")[0]
            # GTF is one-based and inclusive; BED is zero-based and half-open.
            tss = int(start) - 1 if strand == "+" else int(end) - 1
            record = (
                chrom,
                tss,
                strand,
                meta["transcript_id"].split(".")[0],
                meta["gene_name"],
                meta["gene_type"],
            )
            by_gene.setdefault(gene_id, set()).add(record)

    # A single record gives one unambiguous representative TSS for the gene.
    unique = {
        gene_id: next(iter(records))
        for gene_id, records in by_gene.items()
        if len(records) == 1
    }
    chrom_order = {
        chrom: i
        for i, chrom in enumerate([*(f"chr{i}" for i in range(1, 23)), "chrX", "chrY"])
    }
    rows = sorted(
        (
            (chrom, tss, tss + 1, gene_id, gene_name, strand, transcript_id, gene_type)
            for gene_id, (chrom, tss, strand, transcript_id, gene_name, gene_type)
            in unique.items()
        ),
        key=lambda row: (chrom_order[row[0]], row[1], row[3]),
    )

    with gzip.open(TSS, "wt") as output:
        for row in rows:
            output.write("\t".join(map(str, row)) + "\n")

    GTF.unlink()
    print(f"{len(rows):,} genes with one Ensembl-canonical TSS")
    print(f"{len(by_gene) - len(rows):,} genes excluded because the canonical TSS was not unique")
    print(TSS)


if __name__ == "__main__":
    main()

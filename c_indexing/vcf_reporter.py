from datetime import datetime

def generate_vcf_report(alignments: list[dict], chrom: str = "chr1") -> str:
    """Formats aligned sequence variants into standard VCF v4.2 output."""
    lines = [
        "##fileformat=VCFv4.2",
        f"##fileDate={datetime.now().strftime('%Y%m%d')}",
        "##source=GenomicSequenceAlignerCUDA",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
    ]
    for idx, aln in enumerate(alignments, start=1):
        lines.append(
            f"{chrom}\t{aln['pos']}\trs{idx}\t{aln['ref']}\t{aln['alt']}\t{aln['score']}\tPASS\tDP=100"
        )
    return "\n".join(lines)

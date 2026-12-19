from cuda_kernels.cigar import compute_cigar_and_identity

def format_sam_record(
    qname: str,
    rname: str,
    pos: int,
    seq: str,
    ref_slice: str,
    mapq: int = 60,
    flag: int = 0,
    cigar: str | None = None,
) -> str:
    """Formats a local alignment into a standard tab-delimited SAM record."""
    if cigar is None:
        cigar, _ = compute_cigar_and_identity(seq, ref_slice)
    qual = "I" * len(seq)
    fields = [
        qname,
        str(flag),
        rname,
        str(pos),
        str(mapq),
        cigar,
        "*",
        "0",
        "0",
        seq,
        qual,
    ]
    return "\t".join(fields)

def export_sam_file(records: list[str], reference_name: str = "chr1", ref_length: int = 10000) -> str:
    """Generates a complete SAM payload with @HD and @SQ headers."""
    lines = [
        "@HD\tVN:1.6\tSO:coordinate",
        f"@SQ\tSN:{reference_name}\tLN:{ref_length}",
    ]
    lines.extend(records)
    return "\n".join(lines) + "\n"

if __name__ == "__main__":
    rec = format_sam_record("read_001", "chr1", 101, "GATTACA", "GATACA")
    print(export_sam_file([rec]))

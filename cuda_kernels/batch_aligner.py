from cuda_kernels.seed_and_extend import align_read_seed_and_extend
from c_indexing.sam_exporter import format_sam_record, export_sam_file

def run_batch_alignment(reference: str, reads: dict[str, str], ref_name: str = "chr1") -> str:
    """Aligns a dictionary of {read_id: sequence} against a reference and returns SAM output."""
    sam_records = []
    for read_id, seq in reads.items():
        hit = align_read_seed_and_extend(reference, seq)
        if hit is not None:
            ref_pos = hit["ref_pos"]
            ref_slice = reference[ref_pos : ref_pos + len(seq)]
            record = format_sam_record(
                qname=read_id,
                rname=ref_name,
                pos=ref_pos + 1,
                seq=seq,
                ref_slice=ref_slice,
                mapq=int(hit["identity_pct"] * 0.6),
                cigar=hit["cigar"],
            )
            sam_records.append(record)
    return export_sam_file(sam_records, reference_name=ref_name, ref_length=len(reference))

if __name__ == "__main__":
    ref_genome = "ACGTGATTACAGCTAGCTAGCATCGGATTACAGCT"
    sample_reads = {
        "read_001": "GATTACA",
        "read_002": "GCTAGCT",
    }
    print(run_batch_alignment(ref_genome, sample_reads))

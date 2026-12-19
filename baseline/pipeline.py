from baseline.parser import parse_fasta_chunks
from c_indexing.bwt_index import BWTIndexer
from c_indexing.fm_index import FMIndex
from c_indexing.vcf_reporter import generate_vcf_report
from cuda_kernels.aligner import align_batch_gpu


def _locate_target_window(index: FMIndex, reference: str, seq: str, seed_len: int = 4) -> tuple[int, str] | None:
    """Finds the reference window corresponding to the first matching k-mer seed."""
    upper_seq = seq.upper()
    if len(upper_seq) < seed_len:
        hits = index.find_seed_positions(upper_seq)
        if not hits:
            return None
        ref_start = hits[0]
        return ref_start, reference[ref_start : ref_start + len(upper_seq)]

    for offset in range(len(upper_seq) - seed_len + 1):
        hits = index.find_seed_positions(upper_seq[offset : offset + seed_len])
        if hits:
            ref_start = max(0, hits[0] - offset)
            return ref_start, reference[ref_start : ref_start + len(upper_seq)]
    return None


def run_hybrid_alignment(reference: str, fasta_lines: list[str], min_score: int = 8) -> str:
    """Filters FASTA reads with BWT indexing, aligns candidates on CUDA, and outputs VCF."""
    reference = reference.upper()
    indexer = BWTIndexer(reference)
    fm_index = FMIndex(reference)
    candidate_seqs: list[str] = []
    candidate_starts: list[int] = []
    targets: list[str] = []

    for chunk in parse_fasta_chunks(fasta_lines, chunk_size=50):
        for _, seq in chunk:
            if indexer.has_seed_match(seq, seed_len=4):
                located = _locate_target_window(fm_index, reference, seq, seed_len=4)
                if located is not None:
                    ref_start, target = located
                    candidate_seqs.append(seq)
                    candidate_starts.append(ref_start)
                    targets.append(target)

    if not candidate_seqs:
        return generate_vcf_report([])

    scores = align_batch_gpu(candidate_seqs, targets)

    variants = []
    for seq, target, ref_start, score in zip(candidate_seqs, targets, candidate_starts, scores):
        if int(score) >= min_score:
            for offset, (ref_base, alt_base) in enumerate(zip(target, seq)):
                if ref_base != alt_base:
                    variants.append({
                        "pos": ref_start + offset + 1,
                        "ref": ref_base,
                        "alt": alt_base,
                        "score": int(score),
                    })

    return generate_vcf_report(variants)

if __name__ == "__main__":
    sample_fasta = [
        ">read_1",
        "ACGTACGTAGCT",
        ">read_2_noise",
        "TTTTTTTTTTTT",
        ">read_3_exact",
        "GTAGCTAGCTAA",
        ">read_4_snp",
        "GTAGCTTGCTAA",
    ]
    print(run_hybrid_alignment("ACGTACGTAGCTAGCTAA", sample_fasta))

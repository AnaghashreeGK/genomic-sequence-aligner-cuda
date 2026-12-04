from baseline.parser import parse_fasta_chunks
from c_indexing.bwt_index import BWTIndexer
from c_indexing.vcf_reporter import generate_vcf_report
from cuda_kernels.aligner import align_batch_gpu

def run_hybrid_alignment(reference: str, fasta_lines: list[str], min_score: int = 8) -> str:
    """Filters FASTA reads with BWT indexing, aligns candidates on CUDA, and outputs VCF."""
    indexer = BWTIndexer(reference)
    candidate_headers: list[str] = []
    candidate_seqs: list[str] = []

    for chunk in parse_fasta_chunks(fasta_lines, chunk_size=50):
        for header, seq in chunk:
            if indexer.has_seed_match(seq, seed_len=4):
                candidate_headers.append(header)
                candidate_seqs.append(seq)

    if not candidate_seqs:
        return generate_vcf_report([])

    targets = [reference[: len(s)] for s in candidate_seqs]
    scores = align_batch_gpu(candidate_seqs, targets)

    variants = []
    for idx, (seq, score) in enumerate(zip(candidate_seqs, scores), start=1):
        if int(score) >= min_score:
            variants.append({
                "pos": idx * 100,
                "ref": reference[0],
                "alt": seq[0],
                "score": int(score),
            })

    return generate_vcf_report(variants)

if __name__ == "__main__":
    sample_fasta = [
        ">read_1",
        "ACGTACGTAGCT",
        ">read_2_noise",
        "TTTTTTTTTTTT",
        ">read_3",
        "GTAGCTAGCTAA",
    ]
    print(run_hybrid_alignment("ACGTACGTAGCTAGCTAA", sample_fasta))

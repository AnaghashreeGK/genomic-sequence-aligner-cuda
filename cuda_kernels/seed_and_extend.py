from c_indexing.fm_index import FMIndex
from cuda_kernels.cigar import compute_cigar_and_identity

def align_read_seed_and_extend(
    reference: str,
    read: str,
    seed_len: int = 4,
    flank: int = 4,
) -> dict | None:
    """Finds exact seed hits via FM-Index and runs local Smith-Waterman extension."""
    if len(read) < seed_len:
        return None

    index = FMIndex(reference)
    seed = read[:seed_len]
    hits = index.find_seed_positions(seed)
    if not hits:
        return None

    best_hit = None
    best_identity = -1.0

    for pos in hits:
        start = max(0, pos - flank)
        end = min(len(reference), pos + len(read) + flank)
        ref_window = reference[start:end]
        cigar, identity = compute_cigar_and_identity(read, ref_window)
        if identity > best_identity:
            best_identity = identity
            best_hit = {
                "ref_pos": pos,
                "window_start": start,
                "cigar": cigar,
                "identity_pct": identity,
            }

    return best_hit

if __name__ == "__main__":
    ref = "ACGTGATTACAGCTAGCTAGCATCG"
    query = "GATTACA"
    print("Best Alignment:", align_read_seed_and_extend(ref, query))

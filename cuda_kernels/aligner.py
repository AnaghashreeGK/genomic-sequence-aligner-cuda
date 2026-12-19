import os
os.environ.setdefault("NUMBA_ENABLE_CUDASIM", "1")

import numpy as np
from numba import cuda

BASE_MAP = {"A": 1, "C": 2, "G": 3, "T": 4, "U": 4}

def encode_sequences(seqs: list[str]) -> np.ndarray:
    """Encodes DNA strings into a padded 2D uint8 matrix for coalesced GPU reads."""
    if not seqs:
        return np.zeros((0, 0), dtype=np.uint8)
    max_len = max(len(s) for s in seqs)
    arr = np.zeros((len(seqs), max_len), dtype=np.uint8)
    for idx, seq in enumerate(seqs):
        for pos, ch in enumerate(seq.upper()):
            arr[idx, pos] = BASE_MAP.get(ch, 0)
    return arr

@cuda.jit
def sw_batch_kernel(queries, targets, scores, match, mismatch, gap):
    """One CUDA thread per query-target pair computing Smith-Waterman max score."""
    idx = cuda.grid(1)
    if idx >= queries.shape[0]:
        return

    q_len = queries.shape[1]
    t_len = targets.shape[1]
    prev_row = cuda.local.array(256, dtype=np.int32)
    curr_row = cuda.local.array(256, dtype=np.int32)

    for j in range(t_len + 1):
        prev_row[j] = 0

    best = 0
    for i in range(1, q_len + 1):
        curr_row[0] = 0
        q_base = queries[idx, i - 1]
        for j in range(1, t_len + 1):
            t_base = targets[idx, j - 1]
            if q_base == 0 or t_base == 0:
                curr_row[j] = 0
                continue
            sub = match if q_base == t_base else mismatch
            diag = prev_row[j - 1] + sub
            delete = prev_row[j] + gap
            insert = curr_row[j - 1] + gap
            val = max(0, diag, delete, insert)
            curr_row[j] = val
            if val > best:
                best = val
        for j in range(t_len + 1):
            prev_row[j] = curr_row[j]

    scores[idx] = best

def align_batch_gpu(queries: list[str], targets: list[str], match: int = 2, mismatch: int = -1, gap: int = -1) -> np.ndarray:
    if len(queries) != len(targets):
        raise ValueError("queries and targets must have the same number of sequences")
    if not queries:
        return np.zeros(0, dtype=np.int32)

    q_mat = encode_sequences(queries)
    t_mat = encode_sequences(targets)
    if t_mat.shape[1] >= 256:
        raise ValueError("Target sequence length must be less than 256 bp for local CUDA DP row buffers")
    scores = np.zeros(len(queries), dtype=np.int32)

    d_q = cuda.to_device(q_mat)
    d_t = cuda.to_device(t_mat)
    d_scores = cuda.to_device(scores)

    threads_per_block = 32
    blocks = (len(queries) + threads_per_block - 1) // threads_per_block
    sw_batch_kernel[blocks, threads_per_block](d_q, d_t, d_scores, match, mismatch, gap)
    return d_scores.copy_to_host()

if __name__ == "__main__":
    res = align_batch_gpu(["GATTACA", "ACGTACGT"], ["GCATGCU", "ACGTACGT"])
    print("CUDA Batch Alignment Scores:", res.tolist())

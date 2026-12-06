def compute_cigar_and_identity(seq1: str, seq2: str, match: int = 2, mismatch: int = -1, gap: int = -1) -> tuple[str, float]:
    """Reconstructs local alignment CIGAR string and percent sequence identity."""
    m, n = len(seq1), len(seq2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    trace = [[0] * (n + 1) for _ in range(m + 1)]  # 1=diag, 2=up, 3=left

    best_score = 0
    best_pos = (0, 0)

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sub = match if seq1[i - 1] == seq2[j - 1] else mismatch
            scores = (0, dp[i - 1][j - 1] + sub, dp[i - 1][j] + gap, dp[i][j - 1] + gap)
            best = max(scores)
            dp[i][j] = best
            trace[i][j] = scores.index(best)
            if best > best_score:
                best_score = best
                best_pos = (i, j)

    i, j = best_pos
    ops: list[str] = []
    matches = 0
    while i > 0 and j > 0 and dp[i][j] > 0:
        move = trace[i][j]
        if move == 1:
            ops.append("M")
            if seq1[i - 1] == seq2[j - 1]:
                matches += 1
            i -= 1
            j -= 1
        elif move == 2:
            ops.append("D")
            i -= 1
        else:
            ops.append("I")
            j -= 1

    ops.reverse()
    if not ops:
        return "0M", 0.0

    # Run-length encode CIGAR string (e.g., 4M1I3M)
    cigar_parts: list[str] = []
    curr = ops[0]
    count = 1
    for op in ops[1:]:
        if op == curr:
            count += 1
        else:
            cigar_parts.append(f"{count}{curr}")
            curr = op
            count = 1
    cigar_parts.append(f"{count}{curr}")

    identity = round((matches / len(ops)) * 100.0, 2)
    return "".join(cigar_parts), identity

if __name__ == "__main__":
    cigar, pct = compute_cigar_and_identity("GATTACA", "GATACA")
    print(f"CIGAR: {cigar} | Sequence Identity: {pct}%")

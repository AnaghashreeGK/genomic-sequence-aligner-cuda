def smith_waterman_score(seq1: str, seq2: str, match: int = 2, mismatch: int = -1, gap: int = -1) -> int:
    """Pure Python Smith-Waterman local alignment accuracy benchmark."""
    rows, cols = len(seq1) + 1, len(seq2) + 1
    matrix = [[0] * cols for _ in range(rows)]
    max_score = 0

    for i in range(1, rows):
        for j in range(1, cols):
            diag = matrix[i - 1][j - 1] + (match if seq1[i - 1] == seq2[j - 1] else mismatch)
            delete = matrix[i - 1][j] + gap
            insert = matrix[i][j - 1] + gap
            matrix[i][j] = max(0, diag, delete, insert)
            if matrix[i][j] > max_score:
                max_score = matrix[i][j]
    return max_score

if __name__ == "__main__":
    print("Baseline Alignment Score:", smith_waterman_score("GATTACA", "GCATGCU"))

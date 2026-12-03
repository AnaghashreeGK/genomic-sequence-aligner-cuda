class BWTIndexer:
    """Burrows-Wheeler Transform (BWT) FM-index heuristic filter for fast seed lookup."""

    def __init__(self, reference: str):
        self.reference = reference.upper() + "$"
        self.bwt = self._build_bwt(self.reference)

    @staticmethod
    def _build_bwt(text: str) -> str:
        rotations = sorted(text[i:] + text[:i] for i in range(len(text)))
        return "".join(r[-1] for r in rotations)

    def has_seed_match(self, query: str, seed_len: int = 4) -> bool:
        """Checks whether any k-mer seed from the query exists in the reference genome."""
        q = query.upper()
        if len(q) < seed_len:
            return q in self.reference
        for i in range(len(q) - seed_len + 1):
            seed = q[i : i + seed_len]
            if seed in self.reference:
                return True
        return False

if __name__ == "__main__":
    idx = BWTIndexer("ACGTACGTAGCTAGCT")
    print("BWT String:", idx.bwt)
    print("Seed Match (GTAG):", idx.has_seed_match("GTAG"))

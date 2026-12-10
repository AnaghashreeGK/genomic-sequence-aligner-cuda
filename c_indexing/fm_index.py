class FMIndex:
    """Lightweight Burrows-Wheeler Transform & FM-Index for fast exact seed lookup."""

    def __init__(self, reference: str):
        self.text = reference.upper() + "$"
        self.sa = sorted(range(len(self.text)), key=lambda i: self.text[i:])
        self.bwt = "".join(self.text[i - 1] for i in self.sa)
        self.alphabet = sorted(set(self.bwt))
        self.c_table = self._build_c_table()
        self.occ = self._build_occ_table()

    def _build_c_table(self) -> dict[str, int]:
        counts = {ch: self.bwt.count(ch) for ch in self.alphabet}
        total = 0
        c_table = {}
        for ch in self.alphabet:
            c_table[ch] = total
            total += counts[ch]
        return c_table

    def _build_occ_table(self) -> dict[str, list[int]]:
        occ = {ch: [0] * (len(self.bwt) + 1) for ch in self.alphabet}
        for i, ch in enumerate(self.bwt):
            for sym in self.alphabet:
                occ[sym][i + 1] = occ[sym][i] + (1 if ch == sym else 0)
        return occ

    def find_seed_positions(self, seed: str) -> list[int]:
        """Returns 0-based reference coordinates matching the exact seed."""
        seed = seed.upper()
        top, bottom = 0, len(self.bwt)
        for ch in reversed(seed):
            if ch not in self.c_table:
                return []
            top = self.c_table[ch] + self.occ[ch][top]
            bottom = self.c_table[ch] + self.occ[ch][bottom]
            if top >= bottom:
                return []
        return sorted(self.sa[top:bottom])

if __name__ == "__main__":
    idx = FMIndex("GATTACAGATTACA")
    print("Seed 'GATT' positions:", idx.find_seed_positions("GATT"))

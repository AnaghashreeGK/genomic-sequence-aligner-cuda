import unittest
from baseline.smith_waterman import smith_waterman_score


class TestSmithWatermanSmoke(unittest.TestCase):
    def test_exact_match_score(self):
        score = smith_waterman_score("ACGTACGT", "ACGTACGT")
        self.assertGreater(score, 0)
        self.assertEqual(score, 16)  # 8 matches * 2

    def test_partial_overlap_positive_score(self):
        score = smith_waterman_score("TTACGTAA", "GGACGTCC")
        self.assertGreaterEqual(score, 8)  # "ACGT" matches = 4 * 2

    def test_completely_different_sequences(self):
        score = smith_waterman_score("AAAA", "TTTT")
        self.assertEqual(score, 0)


if __name__ == "__main__":
    unittest.main()
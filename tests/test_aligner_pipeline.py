import unittest
from c_indexing.fm_index import FMIndex
from c_indexing.quality_stats import summarize_variants
from cuda_kernels.seed_and_extend import align_read_seed_and_extend
from cuda_kernels.batch_aligner import run_batch_alignment


class TestGenomicAlignerPipeline(unittest.TestCase):
    def test_fm_index_exact_seed_positions(self):
        idx = FMIndex("GATTACAGATTACA")
        self.assertEqual(idx.find_seed_positions("GATT"), [0, 7])
        self.assertEqual(idx.find_seed_positions("CCCC"), [])

    def test_seed_and_extend_alignment(self):
        ref = "ACGTGATTACAGCTAGCTAGCATCG"
        hit = align_read_seed_and_extend(ref, "GATTACA")
        self.assertIsNotNone(hit)
        self.assertEqual(hit["ref_pos"], 4)
        self.assertGreaterEqual(hit["identity_pct"], 80.0)

    def test_variant_quality_summary(self):
        variants = [
            {"pos": 100, "ref": "A", "alt": "G", "score": 20},
            {"pos": 200, "ref": "A", "alt": "T", "score": 15},
            {"pos": 300, "ref": "C", "alt": "T", "score": 5},
        ]
        stats = summarize_variants(variants, min_qual=10)
        self.assertEqual(stats["passed_filter"], 2)
        self.assertEqual(stats["ti_tv_ratio"], 1.0)

    def test_batch_sam_export(self):
        sam_output = run_batch_alignment("ACGTGATTACAGCTAGCT", {"r1": "GATTACA"})
        self.assertIn("@HD\tVN:1.6", sam_output)
        self.assertIn("r1\t0\tchr1\t5\t", sam_output)


if __name__ == "__main__":
    unittest.main()

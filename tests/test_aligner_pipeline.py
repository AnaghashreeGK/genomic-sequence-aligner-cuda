import unittest
from baseline.pipeline import run_hybrid_alignment
from baseline.smith_waterman import smith_waterman_score
from c_indexing.fm_index import FMIndex
from c_indexing.quality_stats import summarize_variants
from cuda_kernels.aligner import align_batch_gpu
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
        sam_output = run_batch_alignment("ACGTGATTACAGCTAGCT", {"r1": "GATTACA", "r2": "GCTAGCT"})
        self.assertIn("@HD\tVN:1.6", sam_output)
        self.assertIn("r1\t0\tchr1\t5\t60\t7M\t", sam_output)
        self.assertIn("r2\t0\tchr1\t12\t60\t7M\t", sam_output)

    def test_cuda_aligner_mismatched_lengths(self):
        queries = ["GATTACA", "ACGT", "ACGTACGTACGT"]
        targets = ["GCATGCU", "ACGTACGTAC", "ACGT"]
        gpu_scores = align_batch_gpu(queries, targets).tolist()
        cpu_scores = [smith_waterman_score(q, t) for q, t in zip(queries, targets)]
        self.assertEqual(gpu_scores, cpu_scores)

    def test_hybrid_pipeline_real_variant(self):
        fasta = [">r_exact", "ACGTACGTAGCT", ">r_snp", "GTAGCTTGCTAA"]
        vcf = run_hybrid_alignment("ACGTACGTAGCTAGCTAA", fasta, min_score=8)
        self.assertIn("chr1\t13\trs1\tA\tT\t", vcf)
        self.assertNotIn("\tA\tA\t", vcf)


if __name__ == "__main__":
    unittest.main()

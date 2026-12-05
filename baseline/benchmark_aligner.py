import time
from baseline.smith_waterman import smith_waterman_score
from cuda_kernels.aligner import align_batch_gpu

def run_benchmark(num_pairs: int = 32, seq_len: int = 64):
    queries = ["ACGTACGT" * (seq_len // 8) for _ in range(num_pairs)]
    targets = ["ACGTTCGT" * (seq_len // 8) for _ in range(num_pairs)]

    # 1. Pure Python CPU Baseline
    t0 = time.perf_counter()
    cpu_scores = [smith_waterman_score(q, t) for q, t in zip(queries, targets)]
    cpu_ms = (time.perf_counter() - t0) * 1000

    # 2. Numba CUDA Batch Aligner
    t1 = time.perf_counter()
    gpu_scores = align_batch_gpu(queries, targets).tolist()
    gpu_ms = (time.perf_counter() - t1) * 1000

    assert cpu_scores == gpu_scores, "Mismatch between CPU and CUDA scores!"
    print(f"Aligned {num_pairs} pairs (length {seq_len} bp) | Exact Score Match: True")
    print(f"CPU Sequential Time: {cpu_ms:.2f} ms")
    print(f"CUDA Batch Kernel Time: {gpu_ms:.2f} ms")

if __name__ == "__main__":
    run_benchmark()

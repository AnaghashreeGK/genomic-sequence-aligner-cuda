# Genomic Sequence Aligner (CUDA / Python)

**Intern Name:** Anagha Shree GK  
**Intern ID:** INT2026-009655  
**Repository:** https://github.com/AnaghashreeGK/genomic-sequence-aligner-cuda

## Overview
A genomic sequence alignment tool implementing CPU baseline Smith-Waterman scoring, Burrows-Wheeler Transform / FM-Index indexing, and Numba CUDA-accelerated batch alignment kernels with automated smoke testing and benchmarking.

## Project Structure
- `baseline/` – CPU Smith-Waterman implementation, FASTA/FASTQ parser, pipeline, benchmark script (`benchmark_aligner.py`), and `Report.md`
- `c_indexing/` – BWT/FM-Index lookup, quality stats, SAM exporter, and VCF reporter
- `cuda_kernels/` – Numba CUDA batch aligner, CIGAR generator, and seed-and-extend kernels
- `tests/` – Pipeline and smoke unit tests (`test_smoke_aligner.py`)
- `main.py` – CLI entry point

## Verified Benchmark Results
Running `python -m baseline.benchmark_aligner` produces:
- **Workload:** 32 sequence pairs (length 64 bp)
- **Exact Score Match:** `True`
- **CPU Sequential Time:** `29.16 ms`
- **CUDA Batch Kernel Time:** `188.14 ms`

## Quick Start
```powershell
pip install numba
python -m baseline.benchmark_aligner
python -m unittest tests/test_smoke_aligner.py

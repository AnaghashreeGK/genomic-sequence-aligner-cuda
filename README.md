# High-Throughput Genomic Sequence Aligner (CUDA/Python)

**Intern Name:** Anagha Shree GK  
**Intern ID:** INT2026-009655  

## Overview
A high-throughput DNA sequence alignment pipeline orchestrating CUDA/GPU acceleration (via Numba `@cuda.jit`) and Cython heuristic indexing from Python, benchmarked against a pure-Python Smith-Waterman baseline.

## Folder Structure
- `baseline/` – Chunked FASTA/FASTQ ingestion & pure-Python Smith-Waterman benchmark
- `cuda_kernels/` – Numba `@cuda.jit` GPU parallel alignment kernels & zero-copy memory pooling
- `c_indexing/` – Cython Burrows-Wheeler Transform (BWT) pre-filtering & VCF reporting

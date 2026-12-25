# Architecture Overview — Project 2 (`genomic-sequence-aligner-cuda`)

**Intern:** Anagha Shree GK (`INT2026-009655`)  
**Repository:** https://github.com/AnaghashreeGK/genomic-sequence-aligner-cuda

## Pipeline Data Flow
1. **Input Parsing (`baseline/parser.py`):** Loads genomic sequences from FASTA/FASTQ files.
2. **Indexing (`c_indexing/`):** Builds BWT and FM-Index structures for fast sequence lookup, alongside quality statistics, SAM v1.6 export, and variant reporting (Ti/Tv ratio).
3. **Alignment Engines:**
   - **CPU Baseline (`baseline/smith_waterman.py`):** Exact local alignment reference implementation.
   - **CUDA Batch Engine (`cuda_kernels/`):** Numba CUDA batch kernels with seed-and-extend alignment and CIGAR string generation.
4. **Benchmarking & Verification:**
   - `baseline/benchmark_aligner.py` compares CPU sequential vs. CUDA batch runtime and score parity (32 pairs, 64 bp: `29.16 ms` CPU vs. `188.14 ms` CUDA, exact match `True`).
   - `verify_submission.py` and `tests/test_smoke_aligner.py` validate required files and run smoke unit tests.

## Directory Layout
- `main.py` — CLI entry point for running alignment workflows
- `baseline/` — Smith-Waterman baseline, parser, pipeline, benchmark, and `Report.md`
- `c_indexing/` — Indexing, SAM v1.6 export, and variant/quality statistics
- `cuda_kernels/` — Numba CUDA alignment kernels and batch utilities
- `tests/` — Smoke and pipeline unit tests
- `verify_submission.py` — Automated submission file and test check
- `DEMO_GUIDE.md`, `SUBMISSION_CHECKLIST.md`, `VIVA_QA.md`, `CHANGELOG.md` — Review and submission documentation
# Project 2: Genomic Sequence Aligner (CUDA / Python)

**Intern Name:** Anagha Shree GK  
**Intern ID:** INT2026-009655  
**Repository:** https://github.com/AnaghashreeGK/genomic-sequence-aligner-cuda

## Architecture & Modules
- `baseline/`: Reference CPU implementation including FASTA/FASTQ parsing (`parser.py`), Smith-Waterman local alignment (`smith_waterman.py`), pipeline runner (`pipeline.py`), and throughput benchmarking (`benchmark_aligner.py`).
- `c_indexing/`: Burrows-Wheeler Transform (`bwt_index.py`), FM-Index lookup (`fm_index.py`), read quality metrics (`quality_stats.py`), and bioinformatics output exporters (`sam_exporter.py`, `vcf_reporter.py`).
- `cuda_kernels/`: GPU-accelerated alignment logic using Numba CUDA (`aligner.py`, `batch_aligner.py`), seed-and-extend (`seed_and_extend.py`), and CIGAR string generation (`cigar.py`).
- `tests/`: Automated unit tests validating indexing, alignment scoring, and output formatting.
- `main.py`: CLI entry point for running alignments end-to-end.

## Running Locally
```powershell
pip install numba
python -m baseline.benchmark_aligner

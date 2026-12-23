# Project 2 — Viva Q&A & Quick Reference

**Project:** Genomic Sequence Aligner (CUDA / Python)  
**Intern:** Anagha Shree GK (`INT2026-009655`)  
**Repository:** https://github.com/AnaghashreeGK/genomic-sequence-aligner-cuda

## Common Evaluator Questions

### 1. What does this project do?
It aligns genomic DNA sequences by pairing an exact CPU Smith-Waterman baseline with a Numba CUDA batch aligner, alongside BWT/FM-Index structures, SAM v1.6 export, and variant quality reporting (including Ti/Tv ratio statistics).

### 2. Why is CUDA slower than CPU on the 32-pair benchmark?
On a small batch (32 sequence pairs, 64 bp), GPU kernel launch overhead and host-to-device memory transfer time outweigh the parallel compute savings (CPU: `29.16 ms` vs CUDA: `188.14 ms`). Both produce the exact same alignment scores (`Match: True`). GPU speedups appear on much larger sequence batches and longer reads.

### 3. Why did you commit directly to `main`?
Under Zaalima's SOP guidelines, when all assigned teammates are unresponsive, solo contributors are permitted to commit daily directly to `main` while retaining date-stamped outreach proof and an updated Work Distribution Document.

### 4. How do you verify the repository before review?
Run:
```powershell
python verify_submission.py
python -m baseline.benchmark_aligner
python -m unittest tests/test_smoke_aligner.py
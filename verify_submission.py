
import os
import subprocess
import sys

REQUIRED_PATHS = [
    "README.md",
    "main.py",
    "baseline/benchmark_aligner.py",
    "baseline/smith_waterman.py",
    "baseline/Report.md",
    "cuda_kernels/aligner.py",
    "tests/test_smoke_aligner.py",
]


def main() -> None:
    print("=== Project 2 Submission Check ===")
    missing = [p for p in REQUIRED_PATHS if not os.path.exists(p)]

    for path in REQUIRED_PATHS:
        status = "OK" if path not in missing else "MISSING"
        print(f"[{status}] {path}")

    if missing:
        print(f"\nMissing {len(missing)} file(s): {', '.join(missing)}")
        sys.exit(1)

    print("\nRunning smoke unit tests...")
    result = subprocess.run(
        [sys.executable, "-m", "unittest", "tests/test_smoke_aligner.py"],
        check=False,
    )
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()

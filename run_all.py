"""
Run All Phases — Sentiment Classifier Training Pipeline
========================================================

This script runs all 5 phases in sequence (except Phase 5's interactive mode).
You can also run each phase individually:
    uv run python phase1_dataset.py
    uv run python phase2_tokenization.py
    uv run python phase3_training.py      # This one takes a while!
    uv run python phase4_evaluation.py    # Run after Phase 3
    uv run python phase5_inference.py     # Run after Phase 3 (interactive)
"""

import subprocess
import sys
import time

phases = [
    ("Phase 1: Dataset",      "phase1_dataset.py"),
    ("Phase 2: Tokenization", "phase2_tokenization.py"),
    ("Phase 3: Training",     "phase3_training.py"),
    ("Phase 4: Evaluation",   "phase4_evaluation.py"),
]

for name, script in phases:
    print(f"\n{'#' * 60}")
    print(f"# {name}")
    print(f"{'#' * 60}\n")

    start = time.time()
    result = subprocess.run([sys.executable, script])
    elapsed = time.time() - start

    print(f"\n[{name} completed in {elapsed:.1f}s]")

    if result.returncode != 0:
        print(f"ERROR: {name} failed with return code {result.returncode}")
        sys.exit(1)

print(f"\n{'#' * 60}")
print("# All phases complete!")
print("# Run 'uv run python phase5_inference.py' for interactive mode.")
print(f"{'#' * 60}")

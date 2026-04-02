"""
Batch Test Runner
=================
Runs the Tetris AI with each set of heuristic weights from a CSV file
and logs results (lines cleared, timing) to Tetris_Results.csv.

Usage:
    python run_tests.py                     # Uses TEST_CASES.csv
    python run_tests.py --file custom.csv   # Uses a custom CSV
"""

import pandas as pd
import subprocess
import sys
import argparse


def run_tests(csv_path: str):
    df = pd.read_csv(csv_path).astype(float)
    total = len(df)

    print(f"Running {total} test case(s) from {csv_path}\n")

    for idx, row in df.iterrows():
        h, l, o, b = row['HEIGHT'], row['LINES'], row['HOLES'], row['BUMPINESS']
        print(f"[{idx + 1}/{total}] Weights: height={h}, lines={l}, holes={o}, bumpiness={b}")

        subprocess.run([
            sys.executable, 'tetris_ai.py',
            str(h), str(l), str(o), str(b)
        ])

    print(f"\nDone. Results appended to Tetris_Results.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch-run the Tetris AI with different weight sets.")
    parser.add_argument("--file", default="TEST_CASES.csv", help="Path to CSV with weight columns (HEIGHT, LINES, HOLES, BUMPINESS)")
    args = parser.parse_args()
    run_tests(args.file)

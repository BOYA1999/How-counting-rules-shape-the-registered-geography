"""Recompute the register classifications, province counts, influence and spatial contrasts.

--raw takes the curated primary study input directory, including its frozen
register extracts, classification decisions, comparison tables and boundary geometry.
Dependencies: NumPy, pyproj and Shapely. Run from any working directory.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True, help='Curated primary study input directory')
    parser.add_argument('--out', type=Path, required=True, help='Directory for recalculated tables')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, WEAVING_INPUT_DIR=str(args.raw.resolve()),
               WEAVING_OUTPUT_DIR=str(args.out.resolve()), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    for name in ('analyze_registry', 'compare_registry', 'audit_counting_units',
                 'audit_scope_and_influence', 'analyze_spatial_weights'):
        script = Path(__file__).with_name(name + '.py')
        subprocess.run([sys.executable, '-B', str(script)], env=env, check=True)


if __name__ == '__main__':
    main()

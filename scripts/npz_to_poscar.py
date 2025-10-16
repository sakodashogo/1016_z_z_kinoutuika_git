#!/usr/bin/env python3
"""
scripts/npz_to_poscar.py

A utility script to convert a .npz file (containing R, Z, cell)
into a VASP POSCAR format file.
"""
import sys
import argparse
from pathlib import Path
import numpy as np

try:
    from ase import Atoms
    from ase.io import write
except ImportError:
    print("Error: ASE is required for this script. Please install it (`pip install ase`).", file=sys.stderr)
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Convert .npz structure file to POSCAR format.")
    parser.add_argument('--npz-path', type=Path, required=True,
                        help="Path to the input .npz file.")
    parser.add_argument('--output-path', type=Path, required=True,
                        help="Path to save the output POSCAR file.")
    args = parser.parse_args()

    if not args.npz_path.exists():
        print(f"Error: Input file not found at {args.npz_path}", file=sys.stderr)
        sys.exit(1)

    try:
        data = np.load(args.npz_path)
        R = data['R']
        Z = data['Z']
        cell = data['cell']

        atoms = Atoms(numbers=Z, positions=R, cell=cell, pbc=True)
        
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        write(args.output_path, atoms, format='vasp')
        
        print(f"Successfully converted {args.npz_path.name} to {args.output_path}")

    except Exception as e:
        print(f"An error occurred during conversion: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()
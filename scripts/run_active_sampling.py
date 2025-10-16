#!/usr/bin/env python3
"""
scripts/run_active_sampling.py

Run HDNNP-MD simulation using an ASE calculator with an ensemble of models,
and dynamically sample structures based on uncertainty or extrapolation criteria.
"""
import sys
import argparse
from pathlib import Path
import torch
import numpy as np

# ASE (Atomic Simulation Environment) のインポート
try:
    from ase import units
    from ase.io import read, write
    from ase.md.langevin import Langevin
except ImportError:
    print("Error: ASE is required for this script. Please install it (`pip install ase`).", file=sys.stderr)
    sys.exit(1)

# プロジェクトルートを解決し、sys.pathに追加
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp.ase_calculator import HDNNP_ASE_Calculator

# --- ANSIカラーコード ---
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
def log(message):
    print(f"{GREEN}[INFO]{RESET} {message}")


def main():
    parser = argparse.ArgumentParser(description="Run active sampling with HDNNP-MD.")
    parser.add_argument('--models', nargs='+', required=True, type=Path,
                        help="Paths to the ensemble of trained model files (.pt).")
    parser.add_argument('--initial-structure', type=Path, required=True,
                        help="Path to the initial structure file (e.g., POSCAR, cif).")
    parser.add_argument('--output-dir', type=Path, required=True,
                        help="Directory to save the sampled POSCAR files.")
    parser.add_argument('--md-steps', type=int, default=1000,
                        help="Total number of MD steps to run.")
    parser.add_argument('--temperature', type=float, default=300.0,
                        help="MD simulation temperature in Kelvin.")
    parser.add_argument('--uncertainty-threshold', type=float, default=0.1,
                        help="Force standard deviation threshold (eV/A) to trigger saving.")
    parser.add_argument('--save-interval', type=int, default=50,
                        help="Minimum number of steps between saving structures.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log(f"Output directory for sampled structures: {args.output_dir.resolve()}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    log(f"Using device: {device}")

    log(f"Initializing HDNNP ASE Calculator with {len(args.models)} models...")
    calculator = HDNNP_ASE_Calculator(model_paths=args.models, device=device)

    log(f"Reading initial structure from: {args.initial_structure}")
    atoms = read(args.initial_structure)
    atoms.calc = calculator
    
    dyn = Langevin(atoms, 1.0 * units.fs, temperature_K=args.temperature, friction=0.02)
    
    last_saved_step = -args.save_interval
    uncertain_count = 0
    extrapolated_count = 0

    def process_step(a=atoms):
        nonlocal last_saved_step, uncertain_count, extrapolated_count
        
        step = dyn.get_number_of_steps()
        if step - last_saved_step < args.save_interval:
            return

        forces_std = a.calc.results.get('forces_std')
        is_extrapolated = a.calc.results.get('is_extrapolated', False)
        
        save_reason = None

        if is_extrapolated:
            save_reason = "extrapolated"
            extrapolated_count += 1
            log(f"{BOLD}Step {step}: Extrapolation detected. Saving structure.{RESET}")
        
        elif forces_std is not None:
            max_std = np.max(forces_std)
            if max_std > args.uncertainty_threshold:
                save_reason = "uncertain"
                uncertain_count += 1
                log(f"{BOLD}Step {step}: High uncertainty detected (max_std = {max_std:.4f} eV/A). Saving structure.{RESET}")

        if save_reason:
            count = extrapolated_count if save_reason == "extrapolated" else uncertain_count
            filename = args.output_dir / f"{save_reason}_{count:04d}.poscar"
            write(filename, a, format='vasp')
            last_saved_step = step

    dyn.attach(process_step, interval=1)

    def print_status():
        step = dyn.get_number_of_steps()
        if step % 10 == 0:
            potential_energy = atoms.get_potential_energy()
            kinetic_energy = atoms.get_kinetic_energy()
            # ★★★ 修正箇所: units.ps を units.fs に変更 ★★★
            print(f"Step: {step:>5}, Time: {dyn.get_time():.1f} fs, E_pot: {potential_energy:.4f} eV, E_kin: {kinetic_energy:.4f} eV, Temp: {atoms.get_temperature():.1f} K")
    
    dyn.attach(print_status, interval=10)

    log(f"Starting MD simulation for {args.md_steps} steps at {args.temperature} K...")
    dyn.run(args.md_steps)
    
    log("MD simulation finished.")
    log(f"Saved {uncertain_count} structures due to uncertainty.")
    log(f"Saved {extrapolated_count} structures due to extrapolation.")
    log(f"Total sampled structures: {uncertain_count + extrapolated_count}")

if __name__ == '__main__':
    main()
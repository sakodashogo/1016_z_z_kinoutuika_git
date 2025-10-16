#!/usr/bin/env python3
"""
scripts/select_new_structures.py

アクティブラーニングでサンプリングされた構造候補の中から、
Farthest Point Sampling (FPS) を用いて学習に追加すべき構造を選択し、
その選択過程をPCAプロットで可視化する。
"""
import sys
import json
from pathlib import Path
import numpy as np
import argparse
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torch
import shutil

# ▼▼▼【新規追加】matplotlibをインポート▼▼▼
import matplotlib.pyplot as plt

try:
    from ase.io import read, write
except ImportError:
    print("Error: ASE is required. Please install it (`pip install ase`).", file=sys.stderr)
    sys.exit(1)

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config
from hdnnp.symmetry_calculator import SymmetryCalculator

# --- Utility Functions ---

def log(message, level="INFO"):
    colors = {"INFO": "\033[32m", "WARN": "\033[33m", "ERROR": "\033[31m", "RESET": "\033[0m"}
    print(f"{colors.get(level, '')}[{level}]{colors['RESET']} {message}", file=sys.stderr)

def farthest_point_sampling(points, n_samples):
    if n_samples >= len(points):
        return np.arange(len(points))
    selected_indices = np.zeros(n_samples, dtype=int)
    distances = np.full(len(points), np.inf)
    first_idx = np.random.randint(len(points))
    selected_indices[0] = first_idx
    centroid = points[first_idx]
    dist_to_centroid = np.linalg.norm(points - centroid, axis=1)
    distances = np.minimum(distances, dist_to_centroid)
    for i in range(1, n_samples):
        next_idx = np.argmax(distances)
        selected_indices[i] = next_idx
        new_centroid = points[next_idx]
        dist_to_new_centroid = np.linalg.norm(points - new_centroid, axis=1)
        distances = np.minimum(distances, dist_to_new_centroid)
    return selected_indices

def poscar_to_npz(poscar_path: Path, npz_path: Path):
    atoms = read(poscar_path, format='vasp')
    R = atoms.get_positions().astype(np.float32)
    Z = atoms.get_atomic_numbers().astype(np.int16)
    cell = np.array(atoms.get_cell().array, dtype=np.float32)
    E = np.array(0.0, dtype=np.float32)
    F = np.zeros((len(atoms), 3), dtype=np.float32)
    np.savez_compressed(npz_path, R=R, Z=Z, cell=cell, E=E, F=F)

def get_descriptors(file_stems: list[str], processed_dir: Path, sym_calc: SymmetryCalculator, device: torch.device):
    all_descriptors = []
    descriptor_metadata = []
    for stem in tqdm(file_stems, desc="Calculating descriptors", file=sys.stderr):
        path = processed_dir / f"{stem}.npz"
        if not path.exists(): continue
        data = np.load(path)
        R = torch.from_numpy(data['R']).to(device).float()
        Z = torch.from_numpy(data['Z']).to(device).long()
        cell = torch.from_numpy(data['cell']).to(device).float()
        if R.shape[0] == 0: continue
        with torch.no_grad():
            g_vectors = sym_calc.compute(R, Z, cell)
        all_descriptors.append(g_vectors)
        for i in range(len(g_vectors)):
            descriptor_metadata.append({'file_stem': stem, 'atom_idx': i, 'descriptor': g_vectors[i].cpu().numpy()})
    return torch.cat(all_descriptors, dim=0) if all_descriptors else torch.empty(0), descriptor_metadata

# --- Main Logic ---

def main():
    parser = argparse.ArgumentParser(description="Select new structures for active learning and visualize the process.")
    parser.add_argument('--sampling-dir', type=Path, required=True, help="Directory containing new POSCAR files from HDNNP-MD.")
    parser.add_argument('--checkpoint-dir', type=Path, required=True, help="Path to the experiment's checkpoint directory for config.")
    parser.add_argument('--selected-poscar-dir', type=Path, required=True, help="Directory to save the selected POSCAR files.")
    # ▼▼▼【新規追加】プロット保存用の引数▼▼▼
    parser.add_argument('--plot-output-path', type=Path, required=True, help="Path to save the output PCA plot.")
    parser.add_argument('--selection-percentage', type=float, default=5.0, help="Percentage of the training set size to select as new data.")
    parser.add_argument('--sf-components', nargs='+', type=int, help="List of symmetry function indices to use for PCA. If not specified, all components are used.")
    args = parser.parse_args()
    
    args.selected_poscar_dir.mkdir(parents=True, exist_ok=True)
    args.plot_output_path.parent.mkdir(parents=True, exist_ok=True)

    # ... (初期設定、npz変換、記述子計算は変更なし) ...
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config_path = args.checkpoint_dir / "config_used.json"
    if not config_path.exists():
        sys.exit(log(f"Config file not found: {config_path}", level="ERROR"))
    with open(config_path, 'r') as f:
        config = json.load(f)
    processed_dir = Path(config.get('PROCESSED_DATA_DIR'))
    splits_path = processed_dir / "splits.json"
    if not splits_path.exists():
        sys.exit(log(f"splits.json not found at: {splits_path}", level="ERROR"))
    with open(splits_path, 'r') as f:
        splits = json.load(f)

    log("Converting new POSCAR files to .npz format...")
    new_npz_dir = args.sampling_dir / "npz_converted"
    new_npz_dir.mkdir(exist_ok=True)
    candidate_stems = []
    for poscar_file in sorted(args.sampling_dir.glob("*.poscar")):
        stem = poscar_file.stem
        npz_file = new_npz_dir / f"{stem}.npz"
        poscar_to_npz(poscar_file, npz_file)
        candidate_stems.append(stem)
    if not candidate_stems:
        log("No new POSCAR files found to process. Exiting.", level="WARN")
        sys.exit(0)
    log(f"Converted {len(candidate_stems)} files.")

    log("Initializing SymmetryCalculator...")
    sym_calc = SymmetryCalculator()
    train_stems = splits.get('train', [])
    log("Calculating descriptors for existing training data...")
    train_desc, _ = get_descriptors(train_stems, processed_dir, sym_calc, device)
    log("Calculating descriptors for new candidate structures...")
    candidate_desc, candidate_metadata = get_descriptors(candidate_stems, new_npz_dir, sym_calc, device)
    if candidate_desc.numel() == 0:
        log("Could not compute descriptors for any candidate structures. Exiting.", level="ERROR")
        sys.exit(1)
        
    log("Performing PCA and Farthest Point Sampling...")
    if args.sf_components:
        log(f"Using specified SF components: {args.sf_components}")
        train_desc = train_desc[:, args.sf_components]
        candidate_desc = candidate_desc[:, args.sf_components]
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_desc.cpu().numpy())
    candidate_scaled = scaler.transform(candidate_desc.cpu().numpy())
    n_components = min(50, train_scaled.shape[1], train_scaled.shape[0])
    pca = PCA(n_components=n_components)
    train_pca = pca.fit_transform(train_scaled)
    candidate_pca = pca.transform(candidate_scaled)
    n_train_samples = len(train_stems)
    n_to_select = max(1, int(n_train_samples * (args.selection_percentage / 100.0)))
    log(f"Current training set size: {n_train_samples}. Selecting {n_to_select} new structures ({args.selection_percentage}%).")
    selected_indices = farthest_point_sampling(candidate_pca, n_to_select)
    
    selected_stems = set()
    for idx in selected_indices:
        selected_stems.add(candidate_metadata[idx]['file_stem'])

    # ▼▼▼【新規追加】PCAプロットの描画と保存▼▼▼
    log("Generating PCA plot of the selection process...")
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 既存の訓練データ
    ax.scatter(train_pca[:, 0], train_pca[:, 1], alpha=0.1, s=15, label='Existing Training Atoms', color='blue')
    # 新しい候補
    ax.scatter(candidate_pca[:, 0], candidate_pca[:, 1], alpha=0.4, s=20, label='New Candidate Atoms', color='orange')
    # FPSで選択されたもの
    ax.scatter(candidate_pca[selected_indices, 0], candidate_pca[selected_indices, 1],
               s=100, facecolors='none', edgecolors='red', linewidths=1.5, label=f'Selected Atoms (FPS, n={len(selected_indices)})')

    ax.set_xlabel('Principal Component 1')
    ax.set_ylabel('Principal Component 2')
    ax.set_title('Structure Selection in PCA Space', fontsize=16)
    ax.legend()
    fig.tight_layout()
    plt.savefig(args.plot_output_path, dpi=200)
    plt.close(fig)
    log(f"PCA plot saved to: {args.plot_output_path}")
    # ▲▲▲【新規追加】ここまで▲▲▲

    log(f"Selected {len(selected_stems)} unique structures for the next training cycle.")
    
    for stem in sorted(list(selected_stems)):
        print(stem)
        (new_npz_dir / f"{stem}.npz").rename(processed_dir / f"{stem}.npz")
        original_poscar = args.sampling_dir / f"{stem}.poscar"
        destination_poscar = args.selected_poscar_dir / f"{stem}.poscar"
        if original_poscar.exists():
            shutil.copy(original_poscar, destination_poscar)
    
    log(f"\nCopied {len(selected_stems)} selected POSCAR files to: {args.selected_poscar_dir}", level="INFO")

if __name__ == '__main__':
    main()
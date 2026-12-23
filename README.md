# Reproducibility Package — Table I & York 50 Hz Two-Level Class A Certification

Standalone, zero-internal-dependency reproduction package for:

> **Sergei Trashchenkov**, *"Guaranteed Sub-Second Certification of AI Data-Center Power Smoothing and Grid Oscillations from Two-Level Power-Quality Archives"* (Preprint, 2026).

## Requirements

- Python $\ge$ 3.10
- `numpy`, `pandas` (no SciPy, no external solvers, no internal project imports)

## Public Dataset

Download the open York 50 Hz AI Data Center Training Workloads archive:

- **Data descriptor:** A. A. E. Elsayed, A. A. Al-Obaidi, and H. E. Z. Farag, *"Characterization of High-Resolution AI Data Center Training Workloads on Single and Multiple GPU Nodes,"* *Scientific Data*, vol. 13, no. 1, p. 1268, June 2026. DOI: `10.1038/s41597-026-07496-6`
- **FigShare archive:** DOI `10.6084/m9.figshare.31654879.v1` — https://figshare.com/articles/dataset/High-resolution-AI-Data-Center-Training-Workloads-Dataset/31654879
- **Table I archive member:**
  `High-resolution-AI-Data-Center-Training-Workloads-Dataset_FigShare/Node_Dataset/Text Generation LLMs/B200/Batch_size/LLM_B200_8GPU_Node_Lamma8B_SeqLength2048_Deepspeedds_z3_BatchSize16.csv`
- **Expected CSV SHA-256:** `77e46ce1a25f76b682d8d9fcae6abbc3999929db9db4b8384d353ce38ce22127`

## Quick Start

From any directory containing `reproduce_table1.py`:

```bash
# Reproduce Table I (all 6 regimes, W in {1, 3, 5} s, P_sc^inv & P_sc^raw) directly from the FigShare ZIP:
python3 reproduce_table1.py \
  --zip /path/to/High-resolution-AI-Data-Center-Training-Workloads-Dataset_FigShare.zip \
  --out-dir ./out_table1

# Or directly from the extracted CSV file:
python3 reproduce_table1.py \
  --csv /path/to/LLM_B200_8GPU_Node_Lamma8B_SeqLength2048_Deepspeedds_z3_BatchSize16.csv \
  --out-dir ./out_table1

# Optional: audit all 32 York 50 Hz traces across all 6 regimes (192 cases):
python3 reproduce_table1.py \
  --zip /path/to/High-resolution-AI-Data-Center-Training-Workloads-Dataset_FigShare.zip \
  --out-dir ./out_table1 \
  --all-york
```

## Expected Headline Output (`W = 3.0 s`, `P_sc^inv`, limit `5.00 kW`)

- `AvgOnly [0, P_rated] UB`: `6.497 kW` (`6.50 kW` -> `VERIFY`)
- `Theorem 1b (IEC 200 ms, F_rel = F_exact)`: `4.841 kW` (`4.84 kW` -> `CERTIFIED PASS`)
- `Naive-200ms`: `3.410 kW` (`3.41 kW`)
- Exact counterexample $p^*(t) \in \mathcal{F}_{\mathrm{meter}}^{\mathrm{exact}}$: `|y(p*)| = 4.841 kW` (`+41.99%` above Naive-200ms)
- Register verification across all 20 windows: `max|AVG| = 2.66e-15 kW`, `max|MIN| = 1.78e-15 kW`, `max|MAX| = 8.88e-16 kW`, `box err = 0.00e+00 kW`
- Exported files in `--out-dir`: `table1_reproduced.csv`, `p_star_W3s_Psc_inv.csv`, `archive_registers_W3s.csv`, `manifest.json` (plus `york_all_192_audit.csv` with `--all-york`).

## Integrity Checksums (SHA-256)

See `SHA256SUMS.txt`.

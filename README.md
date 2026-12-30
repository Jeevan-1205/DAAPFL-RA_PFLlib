# DAAPFL-RA: Disaster-Aware Adaptive Personalized Federated Learning with Reliability Aggregation

A federated semantic segmentation framework built on a tailored adaptation of [PFLlib](https://github.com/TsingZ0/PFLlib) for post-disaster building damage assessment on the **xBD** satellite imagery dataset.

---

## 1. Overview

DAAPFL-RA trains a Siamese U-Net across distributed disaster-specific clients without centralizing raw satellite imagery. It combines reliability-aware server aggregation, reliability-guided Adaptive Local Aggregation (`ReliabilityALA`), dynamic proximal regularization, damage-aware tile oversampling, and stabilized hybrid Dice + Focal optimization to mitigate rare damage-class collapse under non-IID conditions.

---

## 2. Research Motivation

Post-disaster building damage assessment from pre/post satellite imagery presents two coupled challenges in federated learning:

1. **Severe Pixel-Level Class Imbalance:** Background and *No Damage* pixels dominate, while *Minor*, *Major*, and *Destroyed* damage pixels are sparse. Naive mini-batch sampling and unstabilized Dice/CE objectives frequently cause **minority-class collapse** (per-class F1 for *Minor*/*Major* drops to `0.0` despite high pixel accuracy).
2. **Non-IID Disaster Heterogeneity:** Partitioning xBD by disaster event type (*Earthquake*, *Flood*, *Hurricane*, *Tornado*, *Tsunami*, *Volcano*, *Wildfire*) creates severe domain and label skew across clients, destabilizing standard FedAvg updates.

---

## 3. DAAPFL-RA Methodology

Implemented in `system/flcore/servers/serverdaapfl.py`, `system/flcore/clients/clientdaapfl.py`, and `system/utils/reliability_ala.py`:

1. **Local Validation Generalization Gain ($G_i$):** Each client partitions its local training data 80/20 (deterministic seed `42`) using `DamageAwareSubset`. Before local training, it evaluates `f1_dam` of the received global model ($\text{F1}_{\text{global}}$) on `val_data`; after local updates, it evaluates $\text{F1}_{\text{local}}$ and computes:
   $$G_i = \sigma\big(\kappa \cdot (\text{F1}_{\text{local}} - \text{F1}_{\text{global}})\big)$$
2. **Optimization Alignment ($A_i$):** On the server, each client's parameter delta $\Delta \theta_i = \theta_i - \theta_g$ is aligned against the global momentum vector $v_g$ (initialized neutrally at `0.5` on Round 1):
   $$A_i = \frac{1 + \cos(\Delta \theta_i, v_g)}{2}$$
3. **EMA Reliability Memory ($\bar{R}_i$) & Temperature-Scaled Aggregation:**
   $$R_i = \omega G_i + (1 - \omega) A_i, \qquad \bar{R}_i \leftarrow \beta_{\text{ema}} \bar{R}_i + (1 - \beta_{\text{ema}}) R_i$$
   $$w_i = \frac{n_i \exp(\bar{R}_i / \tau_{\text{agg}})}{\sum_j n_j \exp(\bar{R}_j / \tau_{\text{agg}})}$$
4. **Reliability-Guided Adaptive Local Aggregation (`ReliabilityALA`):** Learns element-wise local/global interpolation weights $W_i \in [0, 1]$ regularized toward $(1 - \bar{R}_i)$ with L2 penalty $\rho$, preserving personalized weights for reliable clients while pulling unreliable clients toward the global model.
5. **Dynamic Proximal Regularization:** Local updates include $\frac{\alpha_i}{2}\|\theta - \theta_g\|_2^2$ with $\alpha_i = \lambda_{\max} \exp(-\gamma \bar{R}_i)$.

---

## 4. Architecture Overview

| Module | Location | Role |
|---|---|---|
| **Siamese U-Net** | `system/flcore/trainmodel/siamese_unet.py` | Shared ResNet-50 encoder (`encoder.py`), `AbsoluteDifferenceFusion` (`\|post - pre\|` in `fusion.py`), `UNetDecoder` `(256, 128, 64, 32)` (`decoder.py`), and `SegmentationHead` (`self.fc`, compatible with `BaseHeadSplit`). |
| **Hybrid Dice + Focal Loss** | `system/losses/hybrid.py`, `dice.py`, `focal.py` | `0.7 * DiceLoss(include_background=False)` + `0.3 * FocalLoss(gamma=2.0, alpha=class_weights)`. `DiceLoss` clamps absent classes to `dice=1.0` (`loss=0.0`) so batch-absent classes do not distort gradient scale. |
| **Damage-Aware Sampling** | `system/flcore/clients/clientbase.py`, `clientdaapfl.py` | `DamageAwareSubset` + `WeightedRandomSampler` (`damage_sampling_weight: 5.0` in `config.yaml`) across FL clients and centralized training. |
| **LR Scheduling** | `system/flcore/clients/clientbase.py` | Supports `cosine`, `step`, `cosine_warm_restarts` (with `T_0` scaled by local batches/round in `clientbase.py`), and `plateau`. |
| **Metrics & Logging** | `system/flcore/servers/serversegmentation.py`, `system/utils/segmentation_metrics.py` | Logs Pixel Accuracy, Mean Dice, mIoU, `f1_dam` (harmonic mean of classes 1–4), `f1_damage_only` (classes 2–4), `f1_arithmetic`, per-class Dice/IoU/F1, and update statistics to CSVs. |

---

## 5. Dataset Description

- **Dataset:** xBD pre/post-disaster RGB pairs resized to `224x224` (`XBD_IMG_SIZE = 224`).
- **Classes (5):** `0`: Background, `1`: No Damage, `2`: Minor Damage, `3`: Major Damage, `4`: Destroyed.
- **Federated Clients (7 Disaster Types):** `0`: Earthquake, `1`: Flood, `2`: Hurricane, `3`: Tornado, `4`: Tsunami, `5`: Volcano, `6`: Wildfire.
- Split index metadata resides in `dataset/xBD/{train,test}/{0..6}.npz` and `dataset/xBD/config.json` (raw imagery and tile caches are excluded from Git).

---

## 6. Implemented Federated Learning Baselines

All segmentation baselines run through `system/main.py` (`ServerSegmentation` / `clientSegmentation` / `FedALA`):

- **Proposed:** `DAAPFL-RA`
- **Standard FL:** `FedAvg`, `FedProx`, `SCAFFOLD`
- **Personalized / Imbalance-Aware FL:** `FedPer`, `FedRep`, `Ditto`, `pFedMe`, `FedLC`, `FedALA`
- **Bounds:** `Local` (client-only lower bound) and centralized training via `system/train_centralized.py` (upper bound)

---

## 7. Repository Structure

```text
DAAPFL-RA_PFLlib/
├── analysis/                  # H5 LODO summary helper (summarize_results.py)
├── configs/                   # LODO sweep configuration (fedavg_xbd.yaml)
├── dataset/
│   ├── generate_xBD.py        # 7-disaster xBD client split generator
│   ├── utils/dataset_utils.py # Split & NPZ serialization helpers
│   └── xBD/                   # Tracked split indices (0..6.npz) & class stats
├── docs/                      # Setup and migration guide (migration_guide.md)
├── experiments/               # Experiment command notes (centralized_lodo.md)
├── system/
│   ├── config.yaml            # Shared FL & centralized experiment configuration
│   ├── main.py                # Federated training entry point
│   ├── train_centralized.py   # Centralized baseline with checkpointing & LODO
│   ├── hp_search.py           # Optuna / Grid hyperparameter search
│   ├── summarize_results.py   # Trial summary generator
│   ├── run_experiments.py     # Multi-fold LODO runner
│   ├── run_*.sh               # Standard FL run scripts
│   ├── ablation_results/      # Loss ablation CSV & curves (modes A-D)
│   ├── dataset_exposure/      # Client damage exposure report & plots
│   ├── flcore/
│   │   ├── clients/           # Client implementations (DAAPFL-RA + baselines)
│   │   ├── servers/           # Server implementations (DAAPFL-RA + baselines)
│   │   ├── optimizers/        # PerturbedGradientDescent, pFedMe, SCAFFOLD
│   │   └── trainmodel/        # SiameseUNet, encoder, decoder, fusion, backbones
│   ├── losses/                # Dice, Focal, HybridDiceFocalLoss, builders
│   ├── scripts/               # Tile caching, class weights, diagnostics, LODO
│   └── utils/                 # ReliabilityALA, metrics, data_utils, CSVLogger
├── requirements.txt
├── setup_env.sh
└── LICENSE
```

---

## 8. Installation

```bash
chmod +x setup_env.sh
./setup_env.sh
source venv/bin/activate
```

---

## 9. Dataset Preparation

1. Place raw xBD data locally and generate the 7-disaster splits:
   ```bash
   cd dataset
   python generate_xBD.py
   ```
2. Precompute cached 6-channel `.npz` tiles (`dataset/xBD/tile_cache/`):
   ```bash
   cd ../system
   python scripts/prepare_xbd_cache.py --dataset xBD --image_size 224
   ```
3. Optional path overrides (including Kaggle notebooks):
   ```bash
   export DATASET_ROOT=/path/to/dataset
   export XBD_CACHE_ROOT=/path/to/tile_cache
   ```

---

## 10. Training & Evaluation Commands

All training and evaluation scripts run from `system/`:

```bash
cd system

# Proposed DAAPFL-RA (standard 7-client FL)
python main.py --config config.yaml --algorithm DAAPFL-RA -m SiameseUNet -data xBD -nc 7 -gr 50

# Baseline FL comparisons
python main.py --config config.yaml --algorithm FedAvg -m SiameseUNet -data xBD -nc 7 -gr 50
python main.py --config config.yaml --algorithm FedProx -m SiameseUNet -data xBD -nc 7 -gr 50
python main.py --config config.yaml --algorithm FedALA -m SiameseUNet -data xBD -nc 7 -gr 50

# Centralized upper bound
python train_centralized.py --config config.yaml --epochs 50

# Leave-One-Disaster-Out (LODO) evaluation (e.g. holding out client 0)
python main.py --config config.yaml --algorithm DAAPFL-RA --protocol lodo --held_out_idx 0
python train_centralized.py --config config.yaml --held_out_idx 0 --epochs 50

# Hyperparameter search & summary
python hp_search.py --config config.yaml --method grid --epochs_per_trial 25
python summarize_results.py --trials_csv results/hp_search/trials.csv --metric f1_dam
```

---

## 11. Current Implementation Status

- **Complete & Integrated:** `DAAPFL-RA` (`ServerDAAPFL`, `clientDAAPFL`, `ReliabilityALA`), 10 FL baselines, `SiameseUNet`, `HybridDiceFocalLoss` with absent-class Dice clamping, `DamageAwareSubset` + `WeightedRandomSampler`, FL-scaled `CosineAnnealingWarmRestarts` in `clientbase.py`, supplementary F1 logging (`f1_dam`, `f1_damage_only`, `f1_arithmetic`), centralized parity pipeline, hyperparameter search, and Kaggle/env-var path overrides.
- **Included Empirical Artifacts:** Loss ablation metrics (`system/ablation_results/`) and per-client damage exposure analysis (`system/dataset_exposure/`).

---

## 12. Known Limitations & Future Work

1. **Attention Fusion:** `SiameseUNet` currently uses `AbsoluteDifferenceFusion` (`|post - pre|`); disaster-aware attention modules referenced in `blocks.py` and `decoder.py` extension-point docstrings are not yet implemented.
2. **LODO Adaptation:** `protocol: lodo` evaluates **zero-shot generalization** on the held-out disaster client (`held_out_idx`); a local adaptation split (e.g., 30% adaptation / 70% evaluation) is not implemented.
3. **Scheduler Scaling Scope:** FL `T_0` scaling for `cosine_warm_restarts` is implemented in `clientbase.py` (used by `FedAvg`, `FedPer`, `Local`, `FedLC`, `FedALA`, `DAAPFL-RA`), whereas `clientprox.py` and algorithm-specific schedulers in `clientsegmentation.py` (`SCAFFOLD`, `Ditto`, `pFedMe`) still pass unscaled `T_0=args.lr_t0`.
4. **Pending Benchmarks:** Full multi-round comparative runs across all baselines using the newly integrated sampling, Dice-clamping, and scheduler fixes remain to be executed on GPU.

---

## Acknowledgments

Built upon [PFLlib: Personalized Federated Learning Library and Benchmark](https://github.com/TsingZ0/PFLlib).

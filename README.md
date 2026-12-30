# DAAPFL-RA: Disaster-Aware Adaptive Personalized Federated Learning with Reliability Aggregation

A federated semantic segmentation framework built on a tailored adaptation of [PFLlib](https://github.com/TsingZ0/PFLlib) for post-disaster building damage assessment on the **xBD** satellite imagery dataset.

---

## 1. Research Problem & Motivation

Automated post-disaster building damage assessment requires pixel-level semantic segmentation across pre- and post-disaster satellite imagery. In a realistic federated setting where regional agencies or disaster-specific data silos cannot share raw imagery:

1. **Severe Pixel-Level Class Imbalance:** Background and undamaged pixels dominate, while actionable damage classes (*Minor*, *Major*, *Destroyed*) make up a tiny fraction of pixels. Standard cross-entropy or naive mini-batch sampling leads to **minority-class collapse** (per-class F1 for *Minor*/*Major* drops to `0.0` even when Pixel Accuracy and overall mIoU appear high).
2. **Non-IID Disaster Heterogeneity:** Each federated client corresponds to a distinct disaster type (e.g., *Earthquake*, *Flood*, *Hurricane*, *Tornado*, *Tsunami*, *Volcano*, *Wildfire*), causing divergent visual features, label distributions, and update directions across clients.

**DAAPFL-RA** addresses both issues by combining reliability-aware server aggregation, reliability-guided Adaptive Local Aggregation (`ReliabilityALA`), dynamic proximal regularization, damage-aware oversampling, and stabilized hybrid Dice + Focal optimization.

---

## 2. DAAPFL-RA Methodology

Implemented in `system/flcore/servers/serverdaapfl.py`, `system/flcore/clients/clientdaapfl.py`, and `system/utils/reliability_ala.py`:

1. **Local Train/Validation Split & Generalization Gain ($G_i$):**
   Each client splits its local training set 80/20 (deterministic seed `42`) using `DamageAwareSubset`. Before local updates, it evaluates the received global model's `f1_dam` ($\text{F1}_{\text{global}}$) on the local validation split; after local training, it evaluates $\text{F1}_{\text{local}}$ and computes:
   $$G_i = \sigma\big(\kappa \cdot (\text{F1}_{\text{local}} - \text{F1}_{\text{global}})\big)$$
2. **Optimization Alignment ($A_i$):**
   On the server, each client's parameter update $\Delta \theta_i = \theta_i - \theta_g$ is compared against the server's global momentum vector $v_g$ (neutral `0.5` on Round 1):
   $$A_i = \frac{1 + \cos(\Delta \theta_i, v_g)}{2}$$
3. **EMA Reliability Memory ($\bar{R}_i$) & Temperature-Scaled Aggregation:**
   The server fuses validation gain and optimization alignment, updates an exponential moving average per client, and computes aggregation weights:
   $$R_i = \omega G_i + (1 - \omega) A_i, \qquad \bar{R}_i \leftarrow \beta_{\text{ema}} \bar{R}_i + (1 - \beta_{\text{ema}}) R_i$$
   $$w_i = \frac{n_i \exp(\bar{R}_i / \tau_{\text{agg}})}{\sum_j n_j \exp(\bar{R}_j / \tau_{\text{agg}})}$$
4. **Reliability-Guided Adaptive Local Aggregation (`ReliabilityALA`):**
   When receiving the global model, each client learns element-wise interpolation weights $W_i \in [0, 1]$ regularized toward a reliability-guided prior target $(1 - \bar{R}_i)$ with L2 penalty $\rho$—retaining more personalized parameters for reliable clients while pulling unreliable clients closer to the global model.
5. **Dynamic Proximal Regularization:**
   Local optimization includes a proximal term $\frac{\alpha_i}{2}\|\theta - \theta_g\|_2^2$ whose strength decays exponentially with reliability:
   $$\alpha_i = \lambda_{\max} \exp(-\gamma \bar{R}_i)$$

---

## 3. Architecture & Major Components

| Component | Location | Description |
|---|---|---|
| **Siamese U-Net** | `system/flcore/trainmodel/siamese_unet.py` | Shared `ResNetEncoder` (ResNet-50, ImageNet-pretrained) processes 6-channel `[pre_RGB, post_RGB]` inputs; multi-scale features are fused via `AbsoluteDifferenceFusion` (`\|post - pre\|`), decoded by `UNetDecoder` `(256, 128, 64, 32)`, and classified by `SegmentationHead` (`self.fc`, compatible with PFLlib's `BaseHeadSplit`). |
| **Hybrid Loss** | `system/losses/hybrid.py`, `dice.py`, `focal.py` | `0.7 * DiceLoss(include_background=False)` + `0.3 * FocalLoss(gamma=2.0, alpha=class_weights)`. `DiceLoss` clamps absent classes to `dice=1.0` (`loss=0`) to keep the class-mean denominator stable across sparse batches. |
| **Damage-Aware Sampling** | `system/flcore/clients/clientbase.py`, `clientdaapfl.py` | `DamageAwareSubset` proxies `has_damage()` across splits so `WeightedRandomSampler` (`damage_sampling_weight: 5.0`) works consistently in both standard FL clients and DAAPFL-RA. |
| **LR Scheduling** | `system/flcore/clients/clientbase.py` | Supports `cosine`, `step`, `cosine_warm_restarts` (with `T_0` scaled by local batches/round for FL parity), and `plateau`. |
| **Evaluation & Logging** | `system/flcore/servers/serversegmentation.py`, `system/utils/segmentation_metrics.py` | Logs Pixel Accuracy, Mean Dice, mIoU, `f1_dam` (harmonic mean over classes 1–4), `f1_damage_only` (harmonic mean over classes 2–4), `f1_arithmetic`, per-class Dice/IoU/F1, and pre-aggregation update statistics to per-round CSVs and `summary.csv`. |

---

## 4. xBD Dataset & Federated Partitioning

The framework uses pre/post-disaster RGB image pairs and segmentation masks resized to `224x224`:

- **Damage Classes (5):** `0`: Background, `1`: No Damage, `2`: Minor Damage, `3`: Major Damage, `4`: Destroyed.
- **Federated Clients (7 Disaster Types):** `0`: Earthquake, `1`: Flood, `2`: Hurricane, `3`: Tornado, `4`: Tsunami, `5`: Volcano, `6`: Wildfire.
- **Data Pipeline:**
  1. Generate per-client index `.npz` files via `dataset/generate_xBD.py`.
  2. Precompute cached 6-channel tiles (`dataset/xBD/tile_cache/`) via `system/scripts/prepare_xbd_cache.py`.
  3. Set custom data or cache paths via environment variables if needed (including Kaggle environments):
     ```bash
     export DATASET_ROOT=/path/to/dataset
     export XBD_CACHE_ROOT=/path/to/tile_cache
     ```

---

## 5. Supported Baselines & Centralized Parity

- **Federated Baselines (`system/main.py`):** `FedAvg`, `FedProx`, `FedPer`, `FedRep`, `Ditto`, `pFedMe`, `SCAFFOLD`, `FedLC`, `FedALA`, `Local`.
- **Centralized Upper Bound (`system/train_centralized.py`):** Pools client datasets using the same `XBDCachedDataset`, `WeightedRandomSampler`, `HybridDiceFocalLoss`, `SGD(momentum=0.9)`, and checkpointing (`best_model.pt`, `last_model.pt`, `--resume`).

---

## 6. Environment Setup, Training & Evaluation

### Setup
```bash
chmod +x setup_env.sh
./setup_env.sh
source venv/bin/activate
```

### Run Federated Training (from `system/`)
```bash
cd system

# Proposed DAAPFL-RA (reads defaults from config.yaml)
python main.py --config config.yaml --algorithm DAAPFL-RA -m SiameseUNet -data xBD -nc 7 -gr 50

# Baseline comparisons
python main.py --config config.yaml --algorithm FedAvg -m SiameseUNet -data xBD -nc 7 -gr 50
python main.py --config config.yaml --algorithm FedProx -m SiameseUNet -data xBD -nc 7 -gr 50
python main.py --config config.yaml --algorithm FedALA -m SiameseUNet -data xBD -nc 7 -gr 50
```

### Run Centralized Baseline & Hyperparameter Search
```bash
cd system

# Centralized training
python train_centralized.py --config config.yaml --epochs 50

# Leave-One-Disaster-Out (LODO) evaluation (e.g. holding out client 0)
python main.py --config config.yaml --algorithm DAAPFL-RA --protocol lodo --held_out_idx 0
python train_centralized.py --config config.yaml --held_out_idx 0 --epochs 50

# Hyperparameter search (Optuna TPE or grid) and summary table generation
python hp_search.py --config config.yaml --method grid --epochs_per_trial 25
python summarize_results.py --trials_csv results/hp_search/trials.csv --metric f1_dam
```

---

## 7. Current Implementation Status & Known Limitations

- **Implemented & Verified:** End-to-end `DAAPFL-RA` server/client/ALA pipeline, 10 FL baselines, centralized parity script, `HybridDiceFocalLoss` with absent-class Dice clamping, `DamageAwareSubset` + `WeightedRandomSampler`, FL-scaled `CosineAnnealingWarmRestarts` in `clientbase.py`, supplementary damage F1 logging, and Kaggle/env-var path overrides.
- **Known Limitations (Honest Scope):**
  1. **Fusion vs. Attention:** `SiameseUNet` currently uses `AbsoluteDifferenceFusion` (`|post - pre|`); disaster-aware attention modules referenced in `blocks.py` and `decoder.py` docstrings are architectural extension points and are not yet implemented.
  2. **LODO Protocol:** `protocol: lodo` performs **zero-shot evaluation** on the held-out disaster client (`held_out_idx`); a local adaptation split on the held-out client is not implemented.
  3. **Scheduler Scaling Scope:** FL `T_0` scaling for `cosine_warm_restarts` is applied in `clientbase.py` (covering `FedAvg`, `FedPer`, `Local`, `FedLC`, `FedALA`, `DAAPFL-RA`), while `clientprox.py` and algorithm-specific schedulers in `clientsegmentation.py` (`SCAFFOLD`, `Ditto`, `pFedMe`) still initialize `CosineAnnealingWarmRestarts` with raw `T_0=args.lr_t0`.
  4. **Pending Benchmarks:** The latest sampling, Dice-clamping, and scheduler fixes were recently integrated and require fresh multi-round GPU runs to produce updated benchmark comparisons.

---

## Acknowledgments

Built upon [PFLlib: Personalized Federated Learning Library and Benchmark](https://github.com/TsingZ0/PFLlib).

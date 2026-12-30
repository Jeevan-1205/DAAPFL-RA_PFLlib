# Project Migration & Setup Guide

This guide provides a comprehensive, step-by-step plan for migrating your PFLlib / DAAPFL-RA research project to a new machine and getting everything running smoothly from scratch.

> [!IMPORTANT]
> **What to Transfer**
> 1. Zip and transfer your entire `PFLlib` project directory.
> 2. **DO NOT** zip the `venv` folder or any `.conda` environment folders. They contain OS-specific binaries and absolute paths that will break on a new machine. We have explicitly added `venv/` to your `.gitignore` to prevent this.
> 3. If your `dataset/` (like xBD) is exceptionally large, consider transferring it separately or downloading it directly onto the new machine.

---

## 1. Environment Setup

Once you have extracted the project folder on your new machine, navigate into the project directory and run the automated setup script to recreate your exact Python environment.

```bash
cd /path/to/PFLlib

# 1. Ensure the script has execute permissions
chmod +x setup_env.sh

# 2. Run the setup script (this will create 'venv' and install requirements)
./setup_env.sh
```

> [!TIP]
> **Activating the Environment**
> Every time you start a new terminal session to work on this project, you must activate the virtual environment:
> ```bash
> source venv/bin/activate
> ```
> You will know it is active when your terminal prompt is prefixed with `(venv)`.

---

## 2. Verify Your Data

Ensure that your xBD dataset is properly located in the `dataset/` directory (or pointed to via `DATASET_ROOT` / `XBD_CACHE_ROOT`).

To regenerate the 7 disaster-type client splits and build the cached tiles:
```bash
cd dataset
python generate_xBD.py
cd ../system
python scripts/prepare_xbd_cache.py --dataset xBD --image_size 224
```

---

## 3. Running Centralized Training

If you need to establish a centralized baseline (with tqdm progress tracking, CSV logging, and automated checkpointing), run:

```bash
cd system
python train_centralized.py --config config.yaml --epochs 50
```

---

## 4. Running Federated Training (DAAPFL-RA)

To run your federated learning algorithms—including **DAAPFL-RA**—use `main.py` inside the `system/` directory:

```bash
cd system

# Run the DAAPFL-RA algorithm
python main.py --config config.yaml -algo DAAPFL-RA -data xBD -m SiameseUNet -gr 50 -nc 7

# Run other baselines for comparison
python main.py --config config.yaml -algo FedAvg -data xBD -m SiameseUNet -gr 50 -nc 7
python main.py --config config.yaml -algo FedProx -data xBD -m SiameseUNet -gr 50 -nc 7
python main.py --config config.yaml -algo FedALA -data xBD -m SiameseUNet -gr 50 -nc 7
```
> [!NOTE]
> - `-algo`: The algorithm name (e.g., `DAAPFL-RA`, `FedAvg`, `FedProx`, `FedPer`, `FedRep`, `Ditto`, `pFedMe`, `SCAFFOLD`, `FedLC`, `FedALA`, `Local`).
> - `-data`: The dataset name (`xBD`).
> - `-m`: The model architecture (`SiameseUNet`).
> - `-gr`: Number of global rounds.
> - `-nc`: Number of clients (`7` disaster types for xBD).

---

## 5. Summarizing Experiment Results

After experiments complete, round-level and summary metrics (mIoU, Dice, Pixel Accuracy, `f1_dam`, `f1_damage_only`, `f1_arithmetic`) are saved to CSV logs under `system/results/`.

To summarize hyperparameter search trials or LODO fold results:

```bash
cd system
python summarize_results.py --trials_csv results/hp_search/trials.csv --metric f1_dam
```

---

## Troubleshooting

> [!WARNING]
> **CUDA/PyTorch Mismatches**
> If you encounter issues where PyTorch does not detect your GPU on the new machine, it is likely because the new machine has a different CUDA version. If this happens:
> 1. Check your CUDA version: `nvcc --version`
> 2. Reinstall PyTorch specifically for that CUDA version from the [Official PyTorch Website](https://pytorch.org/get-started/locally/).

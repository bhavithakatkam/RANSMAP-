"""
RanSMAP Research Pipeline - Configuration Constants
Based on Hirano & Kobayashi, Computers & Security 150 (2025) 104202.
"""
from pathlib import Path
import os

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset paths: check environment variable, then archive folder, then local dataset/raw
DEFAULT_ARCHIVE = Path(r"C:\archive (1)\RanSMAP\dataset")
LOCAL_RAW = PROJECT_ROOT / "dataset" / "raw"
ENV_RAW = os.environ.get("RANSMAP_DATA_DIR")

if ENV_RAW and Path(ENV_RAW).exists():
    DATASET_ROOT = Path(ENV_RAW)
elif DEFAULT_ARCHIVE.exists():
    DATASET_ROOT = DEFAULT_ARCHIVE
else:
    DATASET_ROOT = LOCAL_RAW

ORIGINAL_DIR = DATASET_ROOT / "original"
EXTRA_DIR = DATASET_ROOT / "extra"
VARIANTS_DIR = DATASET_ROOT / "variants"
MIX_DIR = DATASET_ROOT / "mix"

PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"

# Time-window parameters (paper Section 4.1 & 6.1)
TD = 30.0               # Duration of access patterns in seconds (detection time)
TW = 0.1                # Time window in seconds
EPSILON = 0.1           # Stride / step in seconds
N_STEPS = int(TD / TW)  # Exactly 300 steps per sample (30 / 0.1 = 300)
N_FEATURES = 23         # 5 storage + 18 memory features

# Classes (paper Section 3.1 & Table 4/5)
RANSOMWARE_CLASSES = ["Conti", "Darkside", "LockBit", "REvil", "Ryuk", "WannaCry"]
BENIGN_CLASSES = ["AESCrypt", "Firefox", "Idle", "Office", "SDelete", "Zip"]
ALL_CLASSES = sorted(RANSOMWARE_CLASSES + BENIGN_CLASSES)
BINARY_CLASSES = ["benign", "ransomware"]

# Modeling & Training Hyperparameters (paper Section 5 & 6.1)
CONV_KERNEL_SIZE = 10
MAX_POOL_SIZE = 2
LSTM_UNITS = 256
BATCH_SIZE = 32
EPOCHS = 50
EARLY_STOPPING_PATIENCE = 8
REPEATS = 5
RANDOM_SEED = 42

# Memory type encoding (paper Section 2.3)
TYPE_4KB = 1
TYPE_2MB = 2
TYPE_1GB = 3            # Never observed on Windows 10
TYPE_MMIO = 4

# Expected CSV filenames per execution run
STORAGE_CSVS = ("ata_read.csv", "ata_write.csv")
MEMORY_CSVS = ("mem_read.csv", "mem_write.csv", "mem_readwrite.csv", "mem_exec.csv")
ALL_CSVS = STORAGE_CSVS + MEMORY_CSVS

"""
RanSMAP 23 Behavioral Feature Specifications
Based on Section 4.1, Appendix D.1 and D.2 of Hirano & Kobayashi (2025).
"""
import numpy as np

# Storage features (5 features: chi_s)
STORAGE_FEATURE_NAMES = [
    "T_s_r",  # 0: Average read throughput [bytes/s]
    "T_s_w",  # 1: Average write throughput [bytes/s]
    "V_s_r",  # 2: Variance of read Logical Block Addresses (LBAs)
    "V_s_w",  # 3: Variance of write Logical Block Addresses (LBAs)
    "H_s_w",  # 4: Average Shannon entropy of written storage sectors [0..1]
]

# Memory features (18 features: chi_m)
# 2 Shannon entropy features
MEMORY_ENTROPY_NAMES = [
    "H_m_w",   # 5: Average Shannon entropy of written memory pages
    "H_m_rw",  # 6: Average Shannon entropy of read/write memory pages
]

# 12 page count features (3 page types x 4 operations)
PAGE_TYPES = ["4KB", "2MB", "MMIO"]
OPERATIONS = ["r", "w", "rw", "x"]

MEMORY_COUNT_NAMES = [
    f"C_{p}_{o}" for p in PAGE_TYPES for o in OPERATIONS
]

# 4 Guest Physical Address (GPA) variance features
MEMORY_VARIANCE_NAMES = [
    f"V_m_{o}" for o in OPERATIONS
]

MEMORY_FEATURE_NAMES = MEMORY_ENTROPY_NAMES + MEMORY_COUNT_NAMES + MEMORY_VARIANCE_NAMES

# Complete 23-dimensional feature list
FEATURE_NAMES = STORAGE_FEATURE_NAMES + MEMORY_FEATURE_NAMES
assert len(FEATURE_NAMES) == 23, f"Expected 23 features, got {len(FEATURE_NAMES)}"

FEATURE_SETS = {
    "all": list(range(0, 23)),       # chi   (23 dimensions)
    "storage": list(range(0, 5)),    # chi_s (5 dimensions)
    "memory": list(range(5, 23)),    # chi_m (18 dimensions)
}

# Boolean mask: True for heavy-tailed features that get log1p before z-score scaling.
# Entropy features (H_*) are bounded in [0, 1] and do NOT receive log1p.
LOG_MASK = np.array([not name.startswith("H_") for name in FEATURE_NAMES])

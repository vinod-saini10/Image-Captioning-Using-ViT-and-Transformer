
from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "dataset"
ANNOTATION_DIR = DATASET_DIR / "annotations"

# Official VizWiz splits
TRAIN_IMAGE_DIR = DATASET_DIR / "train"
VAL_IMAGE_DIR = DATASET_DIR / "val"
TEST_IMAGE_DIR = DATASET_DIR / "test"

TRAIN_ANNOTATION_FILE = ANNOTATION_DIR / "train.json"
VAL_ANNOTATION_FILE = ANNOTATION_DIR / "val.json"
TEST_ANNOTATION_FILE = ANNOTATION_DIR / "test.json"

# Backward-compatible aliases
IMAGE_DIR = TRAIN_IMAGE_DIR
ANNOTATION_FILE = TRAIN_ANNOTATION_FILE


# ============================================================
# ARTIFACT PATHS
# ============================================================

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
CHECKPOINT_DIR = ARTIFACT_DIR / "checkpoints"

BEST_CHECKPOINT = CHECKPOINT_DIR / "best_model.pth"
LAST_CHECKPOINT = CHECKPOINT_DIR / "last_model.pth"

VOCAB_FILE = ARTIFACT_DIR / "vocab.json"
HISTORY_FILE = ARTIFACT_DIR / "history.json"


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42


# ============================================================
# DATA PREPROCESSING
# ============================================================

IMAGE_SIZE = 224
MAX_LENGTH = 40
MIN_WORD_FREQ = 2


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

BATCH_SIZE = 2
EPOCHS = 20

LR = 1e-4
WEIGHT_DECAY = 1e-4

PATIENCE = 4
NUM_WORKERS = 0
AMP = True


# ============================================================
# VISION TRANSFORMER
# ============================================================

FREEZE_VIT = True


# ============================================================
# TRANSFORMER DECODER
# ============================================================

EMBED_DIM = 512
HEADS = 8
DECODER_LAYERS = 3
FF_DIM = 2048
DROPOUT = 0.1


# ============================================================
# DECODING STRATEGIES
# ============================================================

BEAM_WIDTH = 5
LENGTH_PENALTY = 0.7

TOP_P = 0.9
TEMPERATURE = 1.0


# ============================================================
# ANNOTATION POLICY
# ============================================================

EXCLUDE_REJECTED_CAPTIONS = True
KEEP_PRECANNED_CAPTIONS = False


# ============================================================
# DEVICE / LOADER SETTINGS
# ============================================================

PIN_MEMORY = True
PERSISTENT_WORKERS = False


# ============================================================
# CREATE ARTIFACT DIRECTORIES
# ============================================================

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

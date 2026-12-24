# Model and training hyper-parameters.
# Those read from TM_* environment variables can be changed without editing this file.
import os as _os
def _envi(n, d): return int(_os.environ.get(n, d))
def _envf(n, d): return float(_os.environ.get(n, d))
DEVICE = "cuda"

# Model size and sequence lengths
LEN_IN = 512
LEN_OUT = 128
NUM_LAYER = _envi("TM_NUM_LAYER", 4)
D_MODEL = 300
NUM_HEADS = _envi("TM_NUM_HEADS", 6)
DFF = _envi("TM_DFF", 1024)
DROPOUT = _envf("TM_DROPOUT", 0.3)
BATCH_SIZE = 24
NUM_WORKERS = 4
NUM_EPOCHS = 100

# Learning rates (one per parameter group)
LR_BASE = 5e-5   
WEIGHT_DECAY = 1e-3
CLIP_NORM = 1.0

# Label smoothing for the summary cross-entropy (0.0 disables it)
LABEL_SMOOTHING = 0.15

SIZE_VOCAB = 40000  # BPE vocabulary size

# MMoE. False is only for the ablation study; train_model() treats None as True.
USE_MMOE = True
MMOE_NUM_EXPERTS = _envi("TM_MMOE_EXPERTS", 4)
MMOE_EXPERT_HIDDEN = 1024
MMOE_GATE_HIDDEN = None
MMOE_DROPOUT = _envf("TM_MMOE_DROPOUT", 0.0)
MMOE_USE_RESIDUAL = True
MMOE_GATE_TEMPERATURE = _envf("TM_MMOE_TEMP", 2.0)
MMOE_RESIDUAL_SCALE = 1.0
WARMUP_MMOE_EPOCHS = 2
MMOE_ENTROPY_LAMBDA = _envf("TM_MMOE_LAMBDA", 0.0)

# BIOES labels
LABELS = {"O": 0, "B": 1, "I": 2, "E": 3, "S": 4}
IGNORE_INDEX = -100  # do not change to 0 (0 is the PAD token and the O label)
PAD_IDX = 0
FREEZE_EMBEDDINGS = False

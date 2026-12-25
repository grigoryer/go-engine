from datetime import date
from pathlib import Path

# File format
MAGIC = b"GONN"
FORMAT_VERSION = 1

# Model architecture
BOARD_SIZE = 9 
INPUT_CHANNELS = 3 # dont touch keep this at 3, black stones, white stones, side to go
HIDDEN_CHANNELS = 16
DEPTH = 32

# Convolution
STEM_KERNEL_SIZE = 5
BODY_KERNEL_SIZES = (3, 3, 1)
CONV_BIAS = False
EPSILLON = 1e-5

# Training
EPOCHS = 100
BATCH_SIZE = 1024
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01  # Set to 0.0 to try symmetry augmentation alone.

# Storage
DTYPE = 0  # 0 = FP32, 1 = FP16
RUN_NAME = f"{date.today():%m-%d}-{DEPTH}-{HIDDEN_CHANNELS}"
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
WEIGHTS_PATH = WEIGHTS_DIR / "pt" / f"model-{RUN_NAME}.pt"
EXPORT_OUTPUT = WEIGHTS_DIR / "serial" / f"weights-{RUN_NAME}.bin"

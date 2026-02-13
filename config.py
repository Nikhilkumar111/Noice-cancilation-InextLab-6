from pathlib import Path

# Project paths - Ensure these folders exist on your E: drive
BASE_DIR = Path(r"E:\inextlab project 6\project")
INPUT_DIR = BASE_DIR / "inputs"
OUTPUT_DIR = BASE_DIR / "outputs"

# Audio settings
# DeepFilterNet2/3 works natively at 48kHz
SAMPLE_RATE = 48000
MODEL_NAME = "indobenchmark/indobert-base-p1"
MAX_LENGTH = 128
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
EPOCHS = 3
NUM_LABELS = 2
MODEL_SAVE_PATH = "models/indobert_demo_model.pt"

KEYWORDS = [
    "aksi", "demo", "turun ke jalan", "long march",
    "massa", "unjuk rasa", "tolak kebijakan", "reformasi"
]

WARNING_THRESHOLD = 0.6
ALERT_THRESHOLD = 0.75

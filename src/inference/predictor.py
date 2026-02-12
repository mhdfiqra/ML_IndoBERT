import torch
from transformers import AutoTokenizer
from src.config import *
from src.model.indobert_classifier import build_model

def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = build_model(MODEL_NAME, NUM_LABELS)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH))
    model.eval()
    return model, tokenizer

def predict(texts: list):
    model, tokenizer = load_model()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    predictions = []
    for text in texts:
        encoding = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH
        ).to(device)

        with torch.no_grad():
            outputs = model(**encoding)
            probs = torch.softmax(outputs.logits, dim=1)
            pred = torch.argmax(probs, dim=1).item()

        predictions.append(pred)

    return predictions

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from src.config import *
from src.dataset.demo_dataset import DemoDataset
from src.model.indobert_classifier import build_model

def train(train_texts, train_labels):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataset = DemoDataset(train_texts, train_labels, tokenizer, MAX_LENGTH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = build_model(MODEL_NAME, NUM_LABELS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0
        for batch in loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            total_loss += loss.item()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1} Loss: {total_loss/len(loader)}")

    torch.save(model.state_dict(), MODEL_SAVE_PATH)

import pandas as pd
from src.config import KEYWORDS, WARNING_THRESHOLD, ALERT_THRESHOLD
from src.preprocessing.cleaner import clean_text
from src.preprocessing.keyword_filter import contains_keyword
from src.inference.predictor import predict
from src.risk.scoring import compute_risk

def run(file_path: str):
    df = pd.read_csv(file_path)

    df["clean_text"] = df["text"].apply(clean_text)
    df_filtered = df[df["clean_text"].apply(lambda x: contains_keyword(x, KEYWORDS))]

    predictions = predict(df_filtered["clean_text"].tolist())
    ratio, status = compute_risk(predictions, WARNING_THRESHOLD, ALERT_THRESHOLD)

    print("====================================")
    print(f"Total Kandidat Tweet: {len(df_filtered)}")
    print(f"Persentase Ajakan Demo: {ratio:.2f}")
    print(f"STATUS DETEKSI DINI: {status}")
    print("====================================")

if __name__ == "__main__":
    run("data/tweets.csv")

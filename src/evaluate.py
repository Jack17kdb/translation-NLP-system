import mlflow
import pandas as pd
import torch
from datasets import Dataset
from transformers import MarianTokenizer, MarianMTModel
import sacrebleu

MODEL_NAME = "Helsinki-NLP/opus-mt-en-fr"
EXPERIMENT_NAME = "translation_en_fr"
RUN_NAME = "marianmt_en_fr_v1_eval"

MAX_LENGTH = 128
BATCH_SIZE = 16

device = "cuda" if torch.cuda.is_available() else "cpu"

df = pd.read_csv("data/processed/translation_v1.csv")
val_df = df[df["split"] == "val"]

dataset = Dataset.from_pandas(val_df)

tokenizer = MarianTokenizer.from_pretrained("../artifacts/tokenizer")
model = MarianMTModel.from_pretrained(
    "mlruns",
    subfolder=None
)

model.to(device)
model.eval()

def generate_translation(batch):
    inputs = tokenizer(
        batch["en"],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(**inputs)

    translations = tokenizer.batch_decode(
        outputs,
        skip_special_tokens=True
    )

    return translations

predictions = []
references = []

for i in range(0, len(dataset), BATCH_SIZE):
    batch = dataset[i:i+BATCH_SIZE]
    preds = generate_translation(batch)

    predictions.extend(preds)
    references.extend(batch["fr"])

bleu = sacrebleu.corpus_bleu(predictions, [references])

mlflow.set_experiment(EXPERIMENT_NAME)

with mlflow.start_run(run_name=RUN_NAME):
    mlflow.log_metric("bleu_score", bleu.score)

print(f"BLEU score: {bleu.score:.2f}")

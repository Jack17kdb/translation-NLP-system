import mlflow
import pandas as pd
import mlflow.pytorch
from datasets import Dataset
from transformers import MarianTokenizer, MarianMTModel, DataCollatorForSeq2Seq, Trainer, TrainingArguments

MODEL_NAME = "Helsinki-NLP/opus-mt-en-fr"
EXPERIMENT_NAME = "translation_en_fr"
RUN_NAME = "marianmt_en_fr_v1"

MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5

df = pd.read_csv("data/processed/translation_v1.csv")

train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "val"]

train_ds = Dataset.from_pandas(train_df)
val_ds = Dataset.from_pandas(val_df)

tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
model = MarianMTModel.from_pretrained(MODEL_NAME)

def tokenize_function(batch):
    model_inputs = tokenizer(
        batch['en'],
        truncation=True,
        padding='max_length',
        max_length=128
    )

    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            batch['fr'],
            truncation=True,
            padding='max_length',
            max_length=128
        )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

train_ds = train_ds.map(tokenize_function, batched=True)
val_ds = val_ds.map(tokenize_function, batched=True)

train_ds.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "labels"]
)

val_ds.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "labels"]
)

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model
)

training_args = TrainingArguments(
    output_dir="../models/translation",
    evaluation_strategy="epoch",
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    logging_steps=100,
    save_total_limit=2,
    fp16=False,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=data_collator
)

mlflow.set_experiment(EXPERIMENT_NAME)

with mlflow.start_run(run_name=RUN_NAME):
    mlflow.log_params({
        "model": MODEL_NAME,
        "tokenizer": "MarianTokenizer",
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE
    })

    trainer.train()

    tokenizer.save_pretrained("../artifacts/tokenizer")
    mlflow.log_artifacts("../artifacts/tokenizer", artifact_path="tokenizer")

    mlflow.pytorch.log_model(
        model,
        artifact_path="translation_model"
    )
    
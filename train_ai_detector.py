# train_ai_detector.py

import pandas as pd
from datasets import Dataset
from transformers import RobertaForSequenceClassification, RobertaTokenizer, Trainer, TrainingArguments

# Step 1: Load your dataset
file_path = r"D:\rrrrr\AI-Content-Detector\AI Generated Essays Dataset.csv"
df = pd.read_csv(file_path)

# Step 2: Rename column to match what HuggingFace expects
df = df.rename(columns={"generated": "labels"})

# Step 3: Load tokenizer and model
model_name = "roberta-base-openai-detector"
tokenizer = RobertaTokenizer.from_pretrained(model_name)
model = RobertaForSequenceClassification.from_pretrained(model_name, num_labels=2)

# Step 4: Tokenize the data
encodings = tokenizer(
    df["text"].tolist(),
    truncation=True,
    padding=True,
    max_length=512
)

# Step 5: Convert to HuggingFace Dataset
dataset = Dataset.from_dict({
    "input_ids": encodings["input_ids"],
    "attention_mask": encodings["attention_mask"],
    "labels": df["labels"].tolist()
})

# Step 6: Define training arguments
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=10,
    save_steps=100,
    save_total_limit=1
)

# Step 7: Define Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

# Step 8: Train the model
trainer.train()

# Step 9: Save the fine-tuned model
model.save_pretrained("./fine_tuned_ai_detector")
tokenizer.save_pretrained("./fine_tuned_ai_detector")

print("✅ Fine-tuning complete. Model saved at ./fine_tuned_ai_detector")

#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
"""
Phase 3 — Training: Fine-Tuning DistilBERT for Sentiment
==========================================================

What is fine-tuning?
- DistilBERT was pre-trained on Wikipedia + BookCorpus to understand English.
- It already knows grammar, word meanings, and context.
- Fine-tuning = taking that general knowledge and teaching it our SPECIFIC task
  (positive vs negative sentiment) by training on SST-2 for a few epochs.
- This is MUCH faster than training from scratch because the model already
  understands language — it just needs to learn what "positive" and "negative" mean.

What you'll learn here:
- How to load a pre-trained model for classification
- What the model's architecture looks like (and how many parameters)
- How to configure training (learning rate, batch size, epochs)
- How to watch loss decrease as the model learns
- How to save the best checkpoint
"""

import os
import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import accuracy_score

# =============================================================================
# Device Detection: Use Apple Silicon GPU (MPS) if available
# =============================================================================
# MPS = Metal Performance Shaders — Apple's GPU framework.
# On Apple Silicon Macs (M1/M2/M3/M4), this gives ~5-10x speedup over CPU.
# If MPS isn't available (e.g., Linux, older Mac), we fall back to CPU.

if torch.backends.mps.is_available():
    device = torch.device("mps")
    print(f"Using device: MPS (Apple Silicon GPU)")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using device: CUDA GPU")
else:
    device = torch.device("cpu")
    print(f"Using device: CPU (this will be slow)")

# =============================================================================
# Step 1: Prepare the data (same as Phase 2)
# =============================================================================
print("=" * 60)
print("PHASE 3: TRAINING")
print("=" * 60)

print("\n--- Preparing data ---")
dataset = load_dataset("glue", "sst2")
split_dataset = dataset["train"].train_test_split(test_size=0.2, seed=42)
train_data = split_dataset["train"]
val_data = split_dataset["test"]

# Using the full dataset for training.
# To experiment faster, you can uncomment below to use a subset:
# TRAIN_SIZE = 5_000
# VAL_SIZE = 1_000
# train_data = train_data.select(range(min(TRAIN_SIZE, len(train_data))))
# val_data = val_data.select(range(min(VAL_SIZE, len(val_data))))

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize_function(examples):
    return tokenizer(
        examples["sentence"],
        padding="max_length",
        truncation=True,
        max_length=128,
    )

train_tokenized = train_data.map(tokenize_function, batched=True)
val_tokenized = val_data.map(tokenize_function, batched=True)

train_tokenized = train_tokenized.rename_column("label", "labels")
val_tokenized = val_tokenized.rename_column("label", "labels")
train_tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
val_tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

print(f"Train: {len(train_tokenized):,} | Val: {len(val_tokenized):,}")

# =============================================================================
# Step 2: Load the pre-trained DistilBERT model
# =============================================================================
# AutoModelForSequenceClassification adds a classification "head" on top of
# DistilBERT. The head is a simple linear layer:
#   hidden_state (768 dims) -> 2 classes (positive/negative)
#
# num_labels=2 tells it this is binary classification.
# The classification head is randomly initialized — that's what we'll train.

print("\n--- Loading DistilBERT model ---")
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2,  # Binary: positive (1) or negative (0)
)

# Move model to the GPU (MPS/CUDA) — this is what makes training fast.
# Without this, the model stays on CPU even if a GPU is available.
model = model.to(device)
print(f"Model moved to: {device}")

# =============================================================================
# Step 3: Count parameters
# =============================================================================
# Understanding model size helps you estimate training time and memory needs.
# "Trainable" parameters are the ones that get updated during training.

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\nModel architecture: {model.config.model_type}")
print(f"Total parameters:     {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Model size (approx):  {total_params * 4 / 1024**2:.0f} MB (in float32)")

# Let's peek at the model structure
print(f"\nModel layers (high level):")
for name, module in model.named_children():
    n_params = sum(p.numel() for p in module.parameters())
    print(f"  {name}: {n_params:,} parameters")

# =============================================================================
# Step 4: Define training configuration
# =============================================================================
# These hyperparameters control HOW the model learns. Each one matters:
#
# - learning_rate: How big each update step is.
#   Too high = model overshoots and never converges.
#   Too low = model learns too slowly or gets stuck.
#   2e-5 is a well-known good default for fine-tuning BERT-family models.
#
# - num_train_epochs: How many times to loop through the entire training set.
#   3 epochs is standard for fine-tuning (more risks overfitting).
#
# - per_device_train_batch_size: How many examples to process at once.
#   16 is small enough to fit in most GPUs, large enough for stable gradients.
#
# - weight_decay: A regularization technique that penalizes large weights.
#   Helps prevent overfitting. 0.01 is a common default.
#
# - eval_strategy / save_strategy: Evaluate and save at the end of each epoch.
#
# - load_best_model_at_end: After training, automatically load the checkpoint
#   with the best validation performance. This prevents using an overfitted model.

print("\n--- Configuring training ---")

output_dir = "./results"
os.makedirs(output_dir, exist_ok=True)

training_args = TrainingArguments(
    output_dir=output_dir,

    # Core training params
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,       # Larger batch for eval (no gradients needed)
    learning_rate=2e-5,
    weight_decay=0.01,

    # Logging — print loss every 50 steps so we can watch it drop
    logging_dir="./logs",
    logging_steps=50,
    logging_strategy="steps",

    # Evaluation and checkpointing — check performance each epoch
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,         # Keep the best model, not the last
    metric_for_best_model="accuracy",    # "Best" = highest accuracy

    # Misc
    seed=42,                             # Reproducibility
    report_to="none",                    # Don't log to wandb/mlflow/etc.
)

print(f"  Epochs:         {training_args.num_train_epochs}")
print(f"  Batch size:     {training_args.per_device_train_batch_size}")
print(f"  Learning rate:  {training_args.learning_rate}")
print(f"  Weight decay:   {training_args.weight_decay}")
print(f"  Logging every:  {training_args.logging_steps} steps")

# Calculate expected number of steps
steps_per_epoch = len(train_tokenized) // training_args.per_device_train_batch_size
total_steps = steps_per_epoch * int(training_args.num_train_epochs)
print(f"  Steps/epoch:    ~{steps_per_epoch}")
print(f"  Total steps:    ~{total_steps}")

# =============================================================================
# Step 5: Define evaluation metric
# =============================================================================
# The Trainer needs a function that computes metrics during evaluation.
# We'll use accuracy for now (Phase 4 will do the full evaluation).

def compute_metrics(eval_pred):
    """Compute accuracy during training.

    Args:
        eval_pred: A tuple of (predictions, labels).
            predictions: shape (n_samples, n_classes) — raw logits
            labels: shape (n_samples,) — true labels

    Returns:
        Dict with metric name -> value.
    """
    logits, labels = eval_pred
    # logits are raw scores for each class. argmax picks the highest-scoring class.
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    return {"accuracy": acc}

# =============================================================================
# Step 6: Create the Trainer and TRAIN
# =============================================================================
# HuggingFace Trainer handles the training loop for us:
# - Iterates over batches
# - Computes loss (cross-entropy for classification)
# - Backpropagates gradients
# - Updates weights with AdamW optimizer
# - Evaluates on the validation set
# - Saves checkpoints
#
# You COULD write this loop yourself (and it's educational to do so), but
# Trainer handles many subtle things: gradient accumulation, mixed precision,
# distributed training, etc.

print("\n--- Starting training ---")
print("Watch the loss drop over time. That's the model learning!\n")

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,
    compute_metrics=compute_metrics,
)

# This is where the magic happens. With MPS + 5K subset, this takes ~5 minutes.
# On CPU with the full 53K dataset, it would take ~90+ minutes.
train_result = trainer.train()

# =============================================================================
# Step 7: Save the best model
# =============================================================================
# Save the fine-tuned model and tokenizer together.
# This way, anyone can load them later for inference.

best_model_path = "./best_model"
trainer.save_model(best_model_path)
tokenizer.save_pretrained(best_model_path)

print(f"\n--- Training complete! ---")
print(f"Best model saved to: {best_model_path}/")
print(f"Training loss (final): {train_result.training_loss:.4f}")

# Show the training history
print(f"\n--- Training history ---")
for entry in trainer.state.log_history:
    if "loss" in entry and "epoch" in entry:
        print(f"  Step {entry.get('step', '?'):>5} | Epoch {entry['epoch']:.1f} | Loss: {entry['loss']:.4f}")
    elif "eval_accuracy" in entry:
        print(f"  {'EVAL':>10} | Epoch {entry['epoch']:.1f} | "
              f"Accuracy: {entry['eval_accuracy']:.4f} | "
              f"Loss: {entry.get('eval_loss', 0):.4f}")

# =============================================================================
# EXPLANATION: What just happened?
# =============================================================================
print("\n" + "=" * 60)
print("WHAT YOU SHOULD HAVE NOTICED:")
print("=" * 60)
print("""
1. THE LOSS DROPPED. It started around 0.5-0.7 and fell to ~0.1-0.2.
   Loss = how wrong the model is. Lower = better.
   Cross-entropy loss for random guessing on 2 classes = ln(2) ~ 0.693.
   So if your initial loss was near 0.69, the model started as a coin flip.

2. VALIDATION ACCURACY increased to ~90%+. This means the model isn't
   just memorizing — it's learning general patterns about sentiment.

3. We used load_best_model_at_end=True. Without this, we'd keep the model
   from the LAST epoch, which might be worse than an earlier one (overfitting).

4. The model has ~66M parameters, but we fine-tuned ALL of them.
   An alternative is to freeze the base model and only train the
   classification head — that's called "feature extraction" and is faster
   but usually less accurate.

5. We saved both the model AND the tokenizer together. They're a pair —
   you need both to make predictions later.

Next up: Phase 4 will do a thorough evaluation — precision, recall, F1,
confusion matrix, and examples where the model fails.
""")

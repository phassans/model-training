"""
Phase 4 — Evaluation: How Good Is Our Model, Really?
======================================================

Why accuracy alone isn't enough:
- Accuracy tells you "what % did you get right overall."
- But what if the model is great at spotting positives but terrible at negatives?
- We need MULTIPLE metrics to get the full picture:
  - Precision: Of everything the model called "positive", how many actually were?
  - Recall: Of all actual positives, how many did the model catch?
  - F1 Score: The harmonic mean of precision and recall (one number that balances both)
  - Confusion Matrix: A 2x2 table showing exactly where mistakes happen

What you'll learn here:
- How to run evaluation on the validation set
- What precision, recall, and F1 actually mean
- How to read a confusion matrix
- How to analyze the model's mistakes (error analysis)
"""

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# =============================================================================
# Step 1: Load the trained model and prepare validation data
# =============================================================================
print("=" * 60)
print("PHASE 4: EVALUATION")
print("=" * 60)

print("\n--- Loading trained model and preparing data ---")

# Load the fine-tuned model we saved in Phase 3
model = AutoModelForSequenceClassification.from_pretrained("./best_model")
tokenizer = AutoTokenizer.from_pretrained("./best_model")

# Prepare validation data (same pipeline and subset as training)
dataset = load_dataset("glue", "sst2")
split_dataset = dataset["train"].train_test_split(test_size=0.2, seed=42)
val_data = split_dataset["test"]

# Using the full validation set.
# To match a training subset, uncomment:
# VAL_SIZE = 1_000
# val_data = val_data.select(range(min(VAL_SIZE, len(val_data))))

def tokenize_function(examples):
    return tokenizer(
        examples["sentence"],
        padding="max_length",
        truncation=True,
        max_length=128,
    )

val_tokenized = val_data.map(tokenize_function, batched=True)
val_tokenized_for_model = val_tokenized.rename_column("label", "labels")
val_tokenized_for_model.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

print(f"Validation set: {len(val_tokenized_for_model):,} examples")
print(f"Model loaded from: ./best_model")

# =============================================================================
# Step 2: Get predictions on the entire validation set
# =============================================================================
# We use the Trainer just for prediction (no training).
# It handles batching and moving data to/from the device automatically.

print("\n--- Running predictions on validation set ---")

trainer = Trainer(model=model)
predictions = trainer.predict(val_tokenized_for_model)

# predictions.predictions has shape (n_samples, 2) — raw logits for each class
# We take argmax to get the predicted class (0 or 1)
logits = predictions.predictions
pred_labels = np.argmax(logits, axis=-1)
true_labels = np.array(val_data["label"])

print(f"Predictions complete: {len(pred_labels):,} examples")

# =============================================================================
# Step 3: Compute all metrics
# =============================================================================
# Let's break down what each metric tells us:
#
# Accuracy:  (correct predictions) / (total predictions)
#            Simple but can be misleading with imbalanced classes.
#
# Precision: (true positives) / (true positives + false positives)
#            "When the model says positive, how often is it right?"
#            High precision = few false alarms.
#
# Recall:    (true positives) / (true positives + false negatives)
#            "Of all actual positives, how many did we catch?"
#            High recall = few missed positives.
#
# F1 Score:  2 * (precision * recall) / (precision + recall)
#            Balances precision and recall into one number.
#            Perfect = 1.0, worst = 0.0.

print("\n--- Classification Metrics ---")

accuracy = accuracy_score(true_labels, pred_labels)
precision = precision_score(true_labels, pred_labels)
recall = recall_score(true_labels, pred_labels)
f1 = f1_score(true_labels, pred_labels)

print(f"  Accuracy:  {accuracy:.4f}  ({accuracy*100:.1f}%)")
print(f"  Precision: {precision:.4f}  ({precision*100:.1f}%)")
print(f"  Recall:    {recall:.4f}  ({recall*100:.1f}%)")
print(f"  F1 Score:  {f1:.4f}  ({f1*100:.1f}%)")

# Full report with per-class breakdown
print(f"\n--- Detailed Classification Report ---")
print(classification_report(
    true_labels, pred_labels,
    target_names=["Negative (0)", "Positive (1)"],
    digits=4,
))

# =============================================================================
# Step 4: Confusion Matrix
# =============================================================================
# The confusion matrix is a 2x2 table:
#
#                    Predicted Negative  |  Predicted Positive
# Actual Negative     True Negative (TN)   False Positive (FP)
# Actual Positive     False Negative (FN)  True Positive (TP)
#
# - TN: Model correctly said "negative" — good!
# - TP: Model correctly said "positive" — good!
# - FP: Model said "positive" but it was actually negative — false alarm
# - FN: Model said "negative" but it was actually positive — missed it

print("--- Confusion Matrix ---")
cm = confusion_matrix(true_labels, pred_labels)
tn, fp, fn, tp = cm.ravel()

print(f"\n                    Predicted")
print(f"                 Neg      Pos")
print(f"  Actual Neg   {tn:>5}    {fp:>5}")
print(f"  Actual Pos   {fn:>5}    {tp:>5}")
print(f"\n  True Negatives:  {tn:,}  (correctly identified negative)")
print(f"  True Positives:  {tp:,}  (correctly identified positive)")
print(f"  False Positives: {fp:,}  (said positive, was actually negative)")
print(f"  False Negatives: {fn:,}  (said negative, was actually positive)")

# Save confusion matrix as an image
try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend (works without display)
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix — SST-2 Sentiment Classification")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print(f"\n  Confusion matrix saved to: confusion_matrix.png")
except ImportError:
    print("\n  (matplotlib/seaborn not available — skipping image)")

# =============================================================================
# Step 5: Error Analysis — Where does the model fail?
# =============================================================================
# Looking at mistakes is one of the MOST valuable things you can do.
# It tells you:
# - Are the mistakes reasonable? (ambiguous sentences)
# - Is there a systematic pattern? (always wrong on sarcasm, etc.)
# - Should you get more training data of a certain type?

print("\n--- Error Analysis: 5 Wrong Predictions ---")
print(f"{'True':<10} {'Predicted':<10} {'Sentence'}")
print("-" * 70)

label_names = {0: "negative", 1: "positive"}
wrong_count = 0

for i in range(len(true_labels)):
    if pred_labels[i] != true_labels[i] and wrong_count < 5:
        true_name = label_names[true_labels[i]]
        pred_name = label_names[pred_labels[i]]
        sentence = val_data[i]["sentence"]
        # Truncate for display
        if len(sentence) > 60:
            sentence = sentence[:60] + "..."
        print(f"{true_name:<10} {pred_name:<10} {sentence}")
        wrong_count += 1

# Count total errors
total_errors = np.sum(pred_labels != true_labels)
print(f"\nTotal misclassifications: {total_errors:,} / {len(true_labels):,} "
      f"({total_errors/len(true_labels)*100:.1f}%)")

# Break down errors by type
neg_as_pos = np.sum((true_labels == 0) & (pred_labels == 1))
pos_as_neg = np.sum((true_labels == 1) & (pred_labels == 0))
print(f"  Negative called Positive: {neg_as_pos:,} (false positives)")
print(f"  Positive called Negative: {pos_as_neg:,} (false negatives)")

# =============================================================================
# EXPLANATION: What just happened?
# =============================================================================
print("\n" + "=" * 60)
print("WHAT YOU SHOULD HAVE NOTICED:")
print("=" * 60)
print("""
1. ACCURACY IS HIGH (~90%+) but look at precision AND recall.
   If precision >> recall, the model is conservative (misses positives).
   If recall >> precision, the model is aggressive (false alarms).
   Ideally both are high and close to each other.

2. THE CONFUSION MATRIX shows the full picture. Most predictions fall
   on the diagonal (correct). Off-diagonal cells are the mistakes.

3. ERROR ANALYSIS is the most insightful part. Common failure patterns:
   - Sarcasm: "Oh great, another sequel" (negative, but uses positive words)
   - Mixed sentiment: "Great acting but terrible plot"
   - Subtle negativity: "It was fine" (technically negative in SST-2)
   - Short/ambiguous: "Interesting" (could go either way)

4. F1 SCORE is usually the single best metric to report for classification.
   It balances precision and recall. If someone asks "how good is your model?"
   F1 is a better answer than accuracy (especially with imbalanced data).

5. These mistakes are NORMAL. Even humans disagree on sentiment for
   borderline sentences. A ~90% accuracy on SST-2 is solid for DistilBERT.

Next up: Phase 5 builds a predict() function so you can test any sentence.
""")

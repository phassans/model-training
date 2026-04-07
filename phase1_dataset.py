"""
Phase 1 — Dataset: Loading, Exploring, and Splitting SST-2
===========================================================

What is SST-2?
- Stanford Sentiment Treebank v2
- Each row is a movie review sentence + a label (0 = negative, 1 = positive)
- It's one of the most common benchmarks for sentiment classification

What you'll learn here:
- How to load a dataset from HuggingFace Hub
- What the raw data looks like
- Whether the classes are balanced (equal number of pos/neg)
- How to split data for training and validation
"""

from datasets import load_dataset

# =============================================================================
# Step 1: Load SST-2 from HuggingFace
# =============================================================================
# HuggingFace 'datasets' library gives us thousands of ready-to-use datasets.
# SST-2 lives inside the "glue" benchmark (a collection of NLP tasks).
# We only want the 'sst2' subset.

print("=" * 60)
print("PHASE 1: DATASET EXPLORATION")
print("=" * 60)

print("\n--- Loading SST-2 dataset from HuggingFace ---")
dataset = load_dataset("glue", "sst2")

# Let's see what we got. The dataset object is like a dictionary of splits.
print(f"\nDataset structure: {dataset}")
print(f"\nAvailable splits: {list(dataset.keys())}")
print(f"Training examples:   {len(dataset['train']):,}")
print(f"Validation examples: {len(dataset['validation']):,}")

# =============================================================================
# Step 2: Look at sample rows
# =============================================================================
# Before doing ANYTHING with data, always look at it first.
# This helps you catch problems early (wrong format, missing values, etc.)

print("\n--- Sample rows from the training set ---")
print(f"{'Label':<8} {'Sentence'}")
print("-" * 60)

for i in range(10):
    row = dataset["train"][i]
    label_name = "positive" if row["label"] == 1 else "negative"
    # Truncate long sentences for display
    sentence = row["sentence"][:80] + ("..." if len(row["sentence"]) > 80 else "")
    print(f"{label_name:<8} {sentence}")

# =============================================================================
# Step 3: Check class distribution
# =============================================================================
# Why does this matter?
# If 95% of your data is positive and 5% negative, a model that ALWAYS predicts
# "positive" gets 95% accuracy — but it's useless. That's called "class imbalance."
# We want roughly balanced classes for reliable training.

print("\n--- Class distribution (training set) ---")
labels = dataset["train"]["label"]
n_positive = sum(labels)
n_negative = len(labels) - n_positive
total = len(labels)

print(f"Positive (1): {n_positive:,}  ({n_positive/total*100:.1f}%)")
print(f"Negative (0): {n_negative:,}  ({n_negative/total*100:.1f}%)")
print(f"Total:        {total:,}")

if abs(n_positive - n_negative) / total < 0.1:
    print("-> Classes are roughly balanced. Good — no special handling needed.")
else:
    print("-> Classes are somewhat imbalanced. We might want to address this.")

# =============================================================================
# Step 4: Create our own train/validation split
# =============================================================================
# SST-2 already has a validation set, but its labels are hidden (-1) in the
# official test split. So we'll make our own 80/20 split from the training data.
#
# Why 80/20?
# - 80% for training: the model learns from this
# - 20% for validation: we check if the model actually learned general patterns
#   (not just memorizing the training data — that's called "overfitting")
#
# seed=42: makes the random split reproducible — you'll get the same split every time

print("\n--- Creating 80/20 train/validation split ---")
split_dataset = dataset["train"].train_test_split(test_size=0.2, seed=42)

# Rename 'test' to 'validation' for clarity (it's not a real test set)
train_data = split_dataset["train"]
val_data = split_dataset["test"]

print(f"Training set:   {len(train_data):,} examples")
print(f"Validation set: {len(val_data):,} examples")

# Quick sanity check: are both splits still balanced?
train_pos = sum(train_data["label"])
val_pos = sum(val_data["label"])
print(f"\nTrain — positive: {train_pos/len(train_data)*100:.1f}%, "
      f"negative: {(1-train_pos/len(train_data))*100:.1f}%")
print(f"Val   — positive: {val_pos/len(val_data)*100:.1f}%, "
      f"negative: {(1-val_pos/len(val_data))*100:.1f}%")

# =============================================================================
# EXPLANATION: What just happened?
# =============================================================================
print("\n" + "=" * 60)
print("WHAT YOU SHOULD HAVE NOTICED:")
print("=" * 60)
print("""
1. SST-2 has ~67K training examples. That's a medium-sized dataset — enough
   to fine-tune a pre-trained model, but not enough to train one from scratch.

2. Each example is just a sentence + a label (0 or 1). Simple and clean.

3. The classes are roughly balanced (~56% positive, ~44% negative).
   This means accuracy will be a meaningful metric.

4. We split the data RANDOMLY with a fixed seed. The seed ensures
   reproducibility — important for scientific work and debugging.

5. Both splits maintain similar class distributions. If they didn't,
   we'd use "stratified" splitting to force it.

Next up: Phase 2 will tokenize these sentences so DistilBERT can read them.
A model can't read English — it needs numbers.
""")

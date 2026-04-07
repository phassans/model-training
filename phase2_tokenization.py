"""
Phase 2 — Tokenization: Converting Text to Numbers
====================================================

Why tokenize?
- Neural networks can't read text. They only understand numbers.
- A tokenizer converts "I love this movie" into a list of integer IDs.
- Each ID maps to a "token" — usually a word or part of a word.

What you'll learn here:
- What DistilBERT's tokenizer does to a sentence
- What input_ids and attention_mask are (and why both matter)
- Why we need padding and truncation
- How to tokenize an entire dataset efficiently
"""

from datasets import load_dataset
from transformers import AutoTokenizer

# =============================================================================
# Step 1: Load the dataset (same as Phase 1)
# =============================================================================
print("=" * 60)
print("PHASE 2: TOKENIZATION")
print("=" * 60)

print("\n--- Loading dataset and creating split ---")
dataset = load_dataset("glue", "sst2")
split_dataset = dataset["train"].train_test_split(test_size=0.2, seed=42)
train_data = split_dataset["train"]
val_data = split_dataset["test"]
print(f"Train: {len(train_data):,} | Val: {len(val_data):,}")

# =============================================================================
# Step 2: Load the DistilBERT tokenizer
# =============================================================================
# Why "distilbert-base-uncased"?
# - "distilbert": a smaller, faster version of BERT (40% smaller, 60% faster)
# - "base": the standard size (not large)
# - "uncased": treats "Hello" and "hello" the same (lowercases everything)
#
# The tokenizer was trained alongside the model — they MUST match.
# Using BERT's tokenizer with DistilBERT (or vice versa) would produce garbage.

print("\n--- Loading DistilBERT tokenizer ---")
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
print(f"Tokenizer type: {type(tokenizer).__name__}")
print(f"Vocabulary size: {tokenizer.vocab_size:,} tokens")

# =============================================================================
# Step 3: See tokenization in action — one sentence
# =============================================================================
# Let's trace exactly what happens to a single sentence.

example_sentence = "This movie was absolutely terrible and I loved every minute of it."

print(f"\n--- Tokenizing a single sentence ---")
print(f"\nRaw sentence: \"{example_sentence}\"")

# Tokenize it
tokens = tokenizer(example_sentence)
print(f"\nAfter tokenization:")
print(f"  input_ids:      {tokens['input_ids']}")
print(f"  attention_mask:  {tokens['attention_mask']}")

# Let's decode each ID back to its token to see the mapping
token_words = tokenizer.convert_ids_to_tokens(tokens["input_ids"])
print(f"\n  Token-by-token breakdown:")
print(f"  {'ID':<8} {'Token':<15} {'Attention'}")
print(f"  {'-'*35}")
for tid, word, mask in zip(tokens["input_ids"], token_words, tokens["attention_mask"]):
    print(f"  {tid:<8} {word:<15} {mask}")

print("""
WHAT ARE THESE?

input_ids: Each number is the token's position in DistilBERT's vocabulary.
  - [CLS] (ID 101): Special "start of sequence" token. BERT-family models
    use the output at this position for classification tasks.
  - [SEP] (ID 102): Special "end of sequence" token.
  - The words in between are your actual sentence, split into sub-word tokens.
    Notice "absolute" + "##ly" — the tokenizer splits rare words into pieces
    it knows. "##" means "this continues the previous word."

attention_mask: Tells the model which tokens are real (1) vs padding (0).
  Right now they're all 1 because there's no padding yet.
""")

# =============================================================================
# Step 4: Why we need padding and truncation
# =============================================================================
# In a batch, all sentences must be the same length (GPUs need fixed-size tensors).
# But sentences have different lengths! So we:
# 1. PAD short sentences with [PAD] tokens (ID 0) to reach the batch's max length
# 2. TRUNCATE long sentences that exceed the model's max (512 tokens for DistilBERT)

short = "Great film."
long_sentence = "This is a really " + "very " * 50 + "long review about a movie."

print("--- Padding and Truncation Demo ---")
print(f"\nShort sentence: \"{short}\"")
print(f"Long sentence:  \"{long_sentence[:60]}...\" ({len(long_sentence.split())} words)")

# Tokenize both together as a batch with padding
batch = tokenizer(
    [short, long_sentence],
    padding=True,        # Pad shorter sequences to match the longest
    truncation=True,     # Cut sequences longer than max_length
    max_length=32,       # We'll use 32 for this demo (normally 128 or 512)
    return_tensors="pt"  # Return PyTorch tensors
)

print(f"\nAfter tokenization (max_length=32, padding=True):")
print(f"  Batch shape: {batch['input_ids'].shape}  (2 sentences x 32 tokens each)")

print(f"\n  Short sentence input_ids (first 15):")
print(f"    {batch['input_ids'][0][:15].tolist()}")
print(f"  Short sentence attention_mask (first 15):")
print(f"    {batch['attention_mask'][0][:15].tolist()}")
print(f"  -> Notice the 0s in attention_mask: those are [PAD] tokens. The model")
print(f"     will IGNORE these positions thanks to the mask.")

print(f"\n  Long sentence input_ids (last 5):")
print(f"    ...{batch['input_ids'][1][-5:].tolist()}")
print(f"  -> The sentence was TRUNCATED to fit in 32 tokens.")
print(f"     Last token is 102 ([SEP]) — the tokenizer ensures it always ends properly.")

# =============================================================================
# Step 5: Tokenize the entire dataset
# =============================================================================
# We'll use .map() to tokenize all examples at once. This is much faster than
# looping through one-by-one because it processes in batches internally.

print("\n--- Tokenizing the full dataset ---")

def tokenize_function(examples):
    """Tokenize a batch of sentences.

    Args:
        examples: A dict with key 'sentence' containing a list of strings.

    Returns:
        Dict with input_ids, attention_mask added for each sentence.

    We use:
    - padding="max_length": pad ALL sentences to exactly max_length tokens.
      This is simpler than dynamic padding and fine for learning.
    - truncation=True: cut anything over max_length.
    - max_length=128: most SST-2 sentences are short, 128 is plenty.
    """
    return tokenizer(
        examples["sentence"],
        padding="max_length",
        truncation=True,
        max_length=128,
    )

# .map() applies our function to every example in the dataset.
# batched=True means it sends chunks of examples at once (faster).
train_tokenized = train_data.map(tokenize_function, batched=True)
val_tokenized = val_data.map(tokenize_function, batched=True)

# Tell the dataset which columns are relevant for the model.
# The model expects: input_ids, attention_mask, labels
# We rename "label" to "labels" (what HuggingFace Trainer expects).
train_tokenized = train_tokenized.rename_column("label", "labels")
val_tokenized = val_tokenized.rename_column("label", "labels")

# Set format to PyTorch tensors and keep only the columns the model needs.
# This drops 'sentence', 'idx', etc. — the model doesn't need raw text.
train_tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
val_tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

print(f"Tokenized training set:   {len(train_tokenized):,} examples")
print(f"Tokenized validation set: {len(val_tokenized):,} examples")

# Let's verify one example
sample = train_tokenized[0]
print(f"\nSample tokenized example:")
print(f"  input_ids shape:      {sample['input_ids'].shape}")
print(f"  attention_mask shape:  {sample['attention_mask'].shape}")
print(f"  label:                 {sample['labels'].item()}")

# =============================================================================
# EXPLANATION: What just happened?
# =============================================================================
print("\n" + "=" * 60)
print("WHAT YOU SHOULD HAVE NOTICED:")
print("=" * 60)
print("""
1. The tokenizer splits text into SUB-WORD tokens, not whole words.
   "absolutely" -> "absolute" + "##ly". This lets the model handle
   words it has never seen by breaking them into known pieces.

2. Every sentence gets two special tokens:
   [CLS] at the start — the model's "summary" position for classification
   [SEP] at the end   — marks the end of the sentence

3. input_ids are the actual token IDs (what the model reads).
   attention_mask tells the model which tokens are real vs padding.
   Without the mask, the model would try to find meaning in [PAD] tokens.

4. We pad to a FIXED length (128) so all tensors in a batch have the
   same shape. GPUs can't handle variable-length inputs efficiently.

5. We tokenized the ENTIRE dataset at once using .map() — this is
   the standard HuggingFace pattern. Much faster than a for-loop.

Next up: Phase 3 will load the actual DistilBERT model and train it
on this tokenized data. This is where the model learns sentiment.
""")

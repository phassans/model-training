"""
Phase 5 — Inference: Using Your Trained Model
===============================================

What is inference?
- Training = teaching the model (expensive, done once)
- Inference = using the model to make predictions (cheap, done many times)
- This is what your model does "in production"

What you'll learn here:
- How to load a saved model for predictions
- How to go from raw text -> prediction + confidence score
- How softmax converts raw logits into probabilities
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =============================================================================
# Step 1: Load the trained model
# =============================================================================
print("=" * 60)
print("PHASE 5: INFERENCE")
print("=" * 60)

print("\n--- Loading trained model ---")
model = AutoModelForSequenceClassification.from_pretrained("./best_model")
tokenizer = AutoTokenizer.from_pretrained("./best_model")

# Put model in evaluation mode.
# This disables dropout (random neuron deactivation used during training).
# During inference, we want deterministic, stable predictions.
model.eval()
print("Model loaded and set to evaluation mode.")

# =============================================================================
# Step 2: Build the predict() function
# =============================================================================

def predict(text: str) -> dict:
    """Predict sentiment for a single sentence.

    The pipeline:
    1. Tokenize the text (same settings as training — this is critical!)
    2. Pass tokens through the model to get raw scores (logits)
    3. Apply softmax to convert logits to probabilities (0-1, sum to 1)
    4. Pick the class with the highest probability

    Args:
        text: Any English sentence.

    Returns:
        Dict with 'label', 'confidence', 'probabilities'.
    """
    # Step 2a: Tokenize — MUST match training settings exactly
    inputs = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt",  # PyTorch tensors
    )

    # Step 2b: Run the model (no gradient computation needed for inference)
    # torch.no_grad() saves memory and speeds up inference
    with torch.no_grad():
        outputs = model(**inputs)

    # Step 2c: Convert logits to probabilities
    # Logits are raw scores like [-1.2, 2.8] — not interpretable directly.
    # Softmax converts them to probabilities like [0.02, 0.98] that sum to 1.
    logits = outputs.logits
    probabilities = torch.softmax(logits, dim=-1)

    # Step 2d: Get the prediction
    pred_class = torch.argmax(probabilities, dim=-1).item()
    confidence = probabilities[0][pred_class].item()

    label_map = {0: "NEGATIVE", 1: "POSITIVE"}

    return {
        "text": text,
        "label": label_map[pred_class],
        "confidence": confidence,
        "negative_prob": probabilities[0][0].item(),
        "positive_prob": probabilities[0][1].item(),
    }

# =============================================================================
# Step 3: Test with example sentences
# =============================================================================

test_sentences = [
    # Clear positive
    "This movie was absolutely fantastic, I loved every second of it!",
    # Clear negative
    "What a waste of time. Terrible acting and a boring plot.",
    # Mixed / tricky
    "The visuals were stunning but the story made no sense.",
    # Sarcasm (hard for models!)
    "Oh wonderful, another generic superhero movie. Just what we needed.",
    # Subtle / neutral
    "It was okay I guess. Nothing special.",
    # Short
    "Masterpiece.",
    "Garbage.",
]

print("\n--- Testing with example sentences ---\n")
for sentence in test_sentences:
    result = predict(sentence)
    bar_len = int(result["confidence"] * 20)
    bar = "#" * bar_len + "-" * (20 - bar_len)
    print(f"  [{bar}] {result['confidence']:.1%} {result['label']}")
    print(f"  \"{sentence}\"")
    print(f"  (neg: {result['negative_prob']:.3f} | pos: {result['positive_prob']:.3f})")
    print()

# =============================================================================
# Step 4: Interactive mode — type your own sentences
# =============================================================================
print("=" * 60)
print("INTERACTIVE MODE")
print("=" * 60)
print("Type a sentence to classify. Type 'quit' to exit.\n")

while True:
    try:
        user_input = input(">>> ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nExiting.")
        break

    if not user_input:
        continue
    if user_input.lower() in ("quit", "exit", "q"):
        print("Goodbye!")
        break

    result = predict(user_input)
    print(f"    {result['label']} ({result['confidence']:.1%} confident)")
    print(f"    neg: {result['negative_prob']:.3f} | pos: {result['positive_prob']:.3f}")
    print()

# =============================================================================
# EXPLANATION: What just happened?
# =============================================================================
print("\n" + "=" * 60)
print("WHAT YOU SHOULD HAVE NOTICED:")
print("=" * 60)
print("""
1. CONFIDENCE VARIES. Clear sentences get 95%+ confidence.
   Ambiguous ones might be 55-65%. The model "knows what it doesn't know"
   (roughly — don't take confidence scores as perfectly calibrated).

2. SARCASM IS HARD. "Oh wonderful, another generic superhero movie" uses
   positive words ("wonderful") but means something negative. Models trained
   on surface patterns struggle with this. You'd need sarcasm-specific
   training data to fix this.

3. MIXED SENTIMENT IS TRICKY. "Visuals were stunning but story made no sense"
   — which label is "correct"? This is genuinely ambiguous, and the model
   has to pick one. The confidence score should be lower for these.

4. THE PREDICT FUNCTION IS SIMPLE. The whole pipeline is:
   text -> tokenize -> model forward pass -> softmax -> argmax
   That's it. The complexity is in the model's weights, not the code.

5. TOKENIZATION MUST MATCH TRAINING. If you trained with max_length=128
   but predict with max_length=64, the model sees different input patterns
   and performs worse. Always match your preprocessing.

CONGRATULATIONS! You've built a complete ML pipeline:
  Dataset -> Tokenization -> Training -> Evaluation -> Inference

Key concepts you've now seen hands-on:
  - Pre-trained models and fine-tuning (transfer learning)
  - Tokenization (sub-word, padding, truncation, attention masks)
  - Training loop (loss, epochs, learning rate, checkpoints)
  - Evaluation metrics (accuracy, precision, recall, F1, confusion matrix)
  - Error analysis (understanding WHERE and WHY the model fails)
  - Inference (softmax, confidence scores, production-ready predict function)
""")

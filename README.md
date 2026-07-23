# MiniGPT Text Generator

A character-level language model implemented in PyTorch, trained on Shakespeare's text (Tiny Shakespeare dataset). This is a minimal implementation exploring GPT-like architectures for character-level text generation.

## Overview

This project implements a **Bigram Language Model** - a simple neural network that predicts the next character given the previous character. It's a minimal implementation inspired by [Andrej Karpathy's "Let's build GPT" series](https://github.com/karpathy/nanoGPT) and uses the Tiny Shakespeare dataset (~1.1M characters).

## Features

- **Character-level tokenization** - 65 unique characters (vocabulary size: 65)
- **Bigram Language Model** - Simple neural network with embedding table
- **Character-level text generation** - Generates Shakespeare-like text character by character
- **PyTorch implementation** - Clean, minimal PyTorch implementation
- **Training on Tiny Shakespeare** - ~1.1M characters from Shakespeare's works

## Project Structure

```
MiniGPT Text Generator/
├── MiniGPT Text Generator.ipynb  # Main Jupyter notebook with implementation
├── bigram.py                      # Standalone PyTorch script for bigram model
├── input.txt                      # Tiny Shakespeare dataset (~1.1M chars)
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Dataset

The dataset is **Tiny Shakespeare** from [karpathy/char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare):
- **Size**: ~1,115,394 characters
- **Vocabulary**: 65 unique characters (letters, punctuation, newlines)
- **Source**: Shakespeare's complete works
- **Train/Val Split**: 90% train / 10% validation

## Model Architecture

### BigramLanguageModel
A simple neural network with an embedding table that predicts the next character given the previous character. The model uses a lookup table where each token directly reads off logits for the next token.

**Architecture Details:**
- Vocabulary Size: 65 characters
- Embedding Dimension: 65 (vocab_size = embed_dim for bigram)
- Parameters: ~4,225 (65 × 65 embedding table)
- Context Length: 8 characters (block_size)
- Batch Size: 32

### Standalone Script (`bigram.py`)
A standalone PyTorch script that implements the bigram model with a complete training loop including evaluation, loss estimation, and text generation.

## Training Details

| Hyperparameter | Value |
|----------------|-------|
| Batch Size | 32 |
| Block Size (Context) | 8 |
| Vocabulary Size | 65 |
| Learning Rate | 1e-2 |
| Max Iterations | 3000 |
| Eval Interval | 300 |
| Eval Iterations | 200 |
| Optimizer | AdamW |
| Loss Function | Cross Entropy |
| Device | CUDA (T4 GPU in Colab) |

## Installation

```bash
# Clone or download the repository
git clone https://github.com/aryandas2911/MiniGPT-Text-Generator.git
cd MiniGPT-Text-Generator

# Install dependencies
pip install -r requirements.txt
# or
pip install torch

# Run the notebook
jupyter notebook "MiniGPT Text Generator.ipynb"

# Or run the standalone script
python bigram.py
```

Or run in **Google Colab** (recommended for GPU):
1. Upload `MiniGPT Text Generator.ipynb` to Colab
2. Enable GPU: Runtime → Change runtime type → GPU → T4
3. Run all cells

## Usage

### Training

The notebook and standalone script (`bigram.py`) train the model with a standard training loop iterating over batches, computing cross-entropy loss, and updating parameters via AdamW optimizer. Periodic evaluation on train/validation sets estimates loss every `eval_interval` iterations.

### Text Generation

The model generates text character by character by sampling from the probability distribution over the vocabulary, conditioned on the previous context.

### Example Output

```
First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?
...
```

## Model Details

### Tokenization
- **Character-level** tokenization (no BPE/subword)
- **Vocabulary**: 65 unique characters
- **Encoding**: Simple character-to-integer mapping
- **Decoding**: Integer-to-character mapping

### Data Loading

Batches are constructed by randomly sampling starting indices from the training or validation split, then stacking sequences of length `block_size` as inputs and targets shifted by one position.

## Results

The bigram model generates character-level text that captures basic character-level statistics but lacks coherent long-range structure (as expected for a bigram model). Sample outputs show character frequency patterns but limited semantic coherence.

### Example Output (after training)

```
First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?
...
```

## Standalone Script (`bigram.py`)

The `bigram.py` file provides a complete, self-contained PyTorch implementation with:
- Complete data loading and preprocessing
- BigramLanguageModel with embedding table
- Training loop with periodic evaluation
- Loss estimation on train/val splits
- Text generation from the trained model

Run with: `python bigram.py`

## Future Enhancements

- [x] Upgrade to **Transformer architecture** (multi-head attention)
- [x] Add **positional embeddings**
- [x] Increase **context window** (block_size)
- [x] Add **layer normalization** and **residual connections**
- [x] Implement **learning rate scheduling**
- [x] Add **evaluation metrics** (perplexity, bits per character)
- [x] Support **BPE tokenization** for larger vocabularies
- [x] Add **wandb/tensorboard logging**
- [x] Implement **model checkpointing**

## References

- [Andrej Karpathy's "Let's build GPT"](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- [nanoGPT](https://github.com/karpathy/nanoGPT)
- [char-rnn](https://github.com/karpathy/char-rnn)
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

## License

This project is for educational purposes. The Tiny Shakespeare dataset is from [karpathy/char-rnn](https://github.com/karpathy/char-rnn) (MIT License).

## Author

**Aryan Das** - AI/ML/DL Projects Portfolio
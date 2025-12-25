
# NUR-V1: 400M Decoder-Only Transformer for Code Synthesis

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)
![Parameters](https://img.shields.io/badge/Parameters-400M-orange)

**NUR-V1** is a compact yet capable Large Language Model (LLM) designed for code synthesis and technical reasoning. It is built using a modern Decoder-Only Transformer architecture, targeting a strong balance between performance and computational efficiency at the ~400M parameter scale.

## 🚀 Abstract

Unlike general-purpose language models, **NUR-V1** is trained on a strictly curated dataset with a **70/30 Code-to-Text ratio**. This hybrid distribution enables the model to learn deep syntactic and semantic structures of programming languages while retaining the ability to follow natural language instructions, comments, and documentation.

The training pipeline leverages modern optimization techniques such as **Flash Attention**, enabling high-throughput training on contemporary GPU hardware (e.g., NVIDIA A100 / H200).

## 🧠 Technical Architecture

NUR-V1 follows a rigorously implemented Decoder-only Transformer design, optimized for stability and efficiency:

*   **Core Architecture**: 32-layer Transformer Decoder
*   **Attention Heads**: 16
*   **Embedding Dimension**: 1024
*   **Context Window**: 2048 tokens (suitable for function- and file-level code generation)

### Optimization Details

*   **Flash Attention Support**: Automatically utilizes PyTorch 2.0+ `scaled_dot_product_attention` for improved memory efficiency.
*   **Weight Tying**: Input embedding weights are shared with the output projection layer to reduce parameter count and improve convergence.
*   **Activation Function**: GELU (Gaussian Error Linear Unit) for smoother gradient propagation.

## 🛠️ Data & Tokenization

*   **Tokenizer**: Custom-trained Byte-Level BPE (Byte Pair Encoding)
*   **Vocabulary Size**: 50,304 tokens (padded for Tensor Core efficiency)
*   **Dataset Composition**:
    *   **70% Source Code**: Python, JavaScript, C++, and system-level programming languages
    *   **30% Technical Natural Language**: Documentation, StackOverflow discussions, and technical manuals

## 🧩 Model Identity & Behavior

**NUR-V1** is released as a base language model without a hard-coded identity embedded into its checkpoints.

The model’s name, role, and behavioral constraints (e.g., identifying itself as “NUR-V1”) are not stored in the trained weights. Instead, identity and behavior are intentionally applied at a higher level via:

1.  **Runtime system prompts** (e.g., `identity.py`)
2.  **Optional instruction-style fine-tuning** using synthetic identity data

This design choice allows developers to:
*   Reuse the same checkpoint for multiple roles or applications
*   Customize behavior without retraining the full model
*   Avoid overfitting identity constraints into the base weights

**When used without an identity layer, NUR-V1 behaves as a generic, code-focused language model.**

## 📦 Installation & Setup

Clone the repository and install dependencies:

```bash
git clone https://github.com/abdulqaderozbek/nur-v1.git
cd nur-v1
pip install -r requirements.txt
```

## 💻 Usage

### Inference (Generation)

Run the model for code completion and generation:

```bash
python inference.py
```

The inference engine supports temperature scaling and top-k sampling for controllable generation behavior.

### Training & Fine-Tuning

To reproduce training or fine-tune the model:

#### 1. Data Preparation
```bash
python prepare_data.py
```
Processes raw text into a binary format for high-throughput dataloading.

#### (Optional) Identity Fine-Tuning
```bash
python create_identity.py
```
This script generates synthetic instruction-style samples defining the model’s self-identification and behavioral constraints. These samples can be merged into the training dataset for lightweight identity alignment.

#### 2. Training Loop
```bash
python train.py
```
Supports:
*   Gradient Accumulation
*   Mixed Precision (BFloat16)
*   Training on limited or large-scale GPU hardware

## 📊 Performance & Benchmarks

*   **Optimized Hardware**: NVIDIA A100 / H200 Tensor Core GPUs
*   **Training Throughput**: High token-per-second rates using Flash Attention kernels

# NUR-V1  
### A 400M Parameter Decoder-Only Transformer for Code Synthesis

NUR-V1 is a compact, research-oriented Large Language Model (LLM) focused on
**code generation, code understanding, and technical reasoning**.

The model is trained **from scratch** using a clean decoder-only Transformer
architecture, with an emphasis on architectural correctness, data quality,
and experimentation under limited compute resources.

This repository represents an **experimental MVP-level research model**, not a
production-ready system.

> **Status:** Experimental · Research MVP · Actively Iterating

---

## 🚀 Abstract

Most large language models are optimized for broad conversational ability.
NUR-V1 instead focuses on **code-centric learning**, prioritizing:

- syntactic correctness  
- logical structure  
- long-context coherence for programming tasks  

The model is trained on a **curated hybrid dataset** dominated by source code,
allowing it to internalize programming patterns while still understanding
technical natural language such as documentation and comments.

NUR-V1 explores how far a ~400M parameter decoder-only model can go when:
- the architecture is kept simple and correct  
- data is deliberately structured  
- training is iteratively validated and adjusted  

---

## 🧠 Model Architecture

NUR-V1 follows a standard **Decoder-Only Transformer** design.

### Core Configuration
- Architecture: Decoder-only Transformer  
- Number of Layers: 32  
- Attention Heads: 16  
- Embedding Dimension: 1024  
- Context Length: 2048 tokens  
- Total Parameters: ~400M  

This scale enables function-level and file-level code generation while remaining
feasible on single-GPU training setups.

---

## ⚙️ Optimization & Training Details

- **Attention Implementation**  
  Uses PyTorch 2.x `scaled_dot_product_attention` when available for improved
  memory efficiency.

- **Weight Tying**  
  Input embedding weights are shared with the output projection layer to reduce
  parameter count and improve convergence.

- **Activation Function**  
  GELU (Gaussian Error Linear Unit)

- **Precision**  
  Mixed precision training supported (FP16 / BF16 depending on hardware)

- **Training Strategy**  
  Training was conducted iteratively with manual interruption to allow
  inspection, checkpointing, and loss evaluation.

---

## 🛠️ Data & Tokenization

- **Tokenizer:** Custom-trained Byte-Level BPE  
- **Vocabulary Size:** 50,304 tokens (aligned for Tensor Core efficiency)

### Dataset Composition
- ~70% Source Code  
  (Python, JavaScript, C++, and other system-level or scripting languages)
- ~30% Technical Natural Language  
  (documentation, comments, technical explanations)

The dataset is intentionally designed to emphasize **structural correctness**
over stylistic fluency.

---

## 🧩 Model Identity & Behavior

NUR-V1 is released as a **base model**.

No identity, personality, or behavioral constraints are embedded into the model
weights. Identity and behavior are applied **externally at runtime** using
system prompts or optional lightweight instruction tuning.

This design allows:
- reuse of the same checkpoint for multiple applications  
- behavioral customization without retraining the base model  
- avoidance of hard-coded identity bias  

Without an identity layer, NUR-V1 behaves as a generic code-focused language model.

---

## 📦 Installation

```bash
git clone https://github.com/abdulqaderozbek/Nur_v1.git
cd Nur_v1
pip install -r requirements.txt
```

## 💻 Usage

### Inference

Run inference for code generation or completion:

```bash
python inference.py
```

Supported features:
- temperature scaling
- top-k sampling
- reproducible generation via random seed control

### Training

To reproduce or continue training:

```bash
python train.py
```

Supported features:
- Gradient accumulation
- Mixed precision training
- Single-GPU workflows

Training was performed under limited compute resources and serves primarily as a
research exploration.

---

## 📊 Training Summary

- **Dataset Size:** ~3.25 GB
- **Training Iterations:** ~1500
- **Final Observed Loss:** ~1.43
- **Training Type:** From-scratch pretraining
- **Hardware:** Single cloud GPU environment

These results reflect an early-stage research model rather than a fully
converged system.

---

## 🎯 Intended Audience

This project is intended for:
- researchers exploring from-scratch Transformer training
- engineers experimenting with custom LLM architectures
- technically curious developers working under constrained resources

---

## 📄 License

This project is released under the MIT License.

You are free to:
- use the code and model
- modify and redistribute
- use it commercially

See the [LICENSE](LICENSE) file for details.

---

## ⚠️ Disclaimer

NUR-V1 is an experimental research project.
Outputs may be incorrect, incomplete, or biased.
Use responsibly.

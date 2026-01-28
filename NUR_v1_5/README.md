
# NUR v1.5 - Cybersecurity Focused Agentic LLM

NUR v1.5 is an evolution of the NUR-V1 model, specifically designed for cybersecurity tasks. It features a ~450M parameter Dense Transformer architecture and an integrated agentic framework for tool use.

## Key Features
- **Parameters:** ~454M (32 layers, 1024 embedding dim, 16 heads).
- **Specialization:** Cybersecurity (Pentesting, CVE analysis, Code security).
- **Agentic Framework:** Implements the ReAct (Reasoning and Acting) pattern.
- **Tool Use:** Capable of generating commands for tools like `nmap` and processing their outputs.
- **Custom Tokenizer:** Trained from scratch on a curated cybersecurity dataset, including special tokens for the agent loop.

## Directory Structure
- `dataset_collector.py`: Fetches cybersecurity data from GitHub and CVE sources.
- `tokenizer_trainer.py`: Trains the domain-specific BPE tokenizer.
- `prepare_dataset.py`: Tokenizes the collected data into a binary format for training.
- `model.py` & `config.py`: The architecture definition.
- `agent.py`: The ReAct framework implementation.
- `train.py`: Training pipeline.
- `inference.py`: Demo script for agentic interaction.

## How to use (Agent Mode)
Run the inference script to see the model in action:
```bash
python -m NUR_v1_5.inference
```

## ReAct Pattern
The model uses special tokens to structure its thinking:
- `<|thought|>`: The model's reasoning about the next step.
- `<|action|>`: The command to execute.
- `<|observation|>`: The result from the tool.
- `<|response|>`: The final answer to the user.


import os
import torch
from .model import NURv1_5
from .config import ModelConfig
from .tokenizer_trainer import NurTokenizerV15
from .agent import NurAgent

class NurInference:
    def __init__(self, checkpoint_path=None):
        self.config = ModelConfig()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Load Tokenizer
        self.tokenizer = NurTokenizerV15()
        tokenizer_path = "NUR_v1_5/nur_tokenizer_v15.json"
        if os.path.exists(tokenizer_path):
            self.tokenizer.tokenizer = self.tokenizer.tokenizer.from_file(tokenizer_path)
        self.config.vocab_size = self.tokenizer.tokenizer.get_vocab_size()

        # Load Model
        self.model = NURv1_5(self.config)
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"Loading weights from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model'])
        else:
            print("Warning: No checkpoint found. Model is using random weights.")

        self.model.to(self.device)
        self.model.eval()

        # Initialize Agent
        self.agent = NurAgent(self.model, self.tokenizer, self.device)

    def chat(self, prompt):
        print(f"\nUser: {prompt}")
        # For this demo, since we don't have a trained model,
        # the agent's internal mock-generation will trigger.
        response = self.agent.run(prompt)
        print(f"\nFinal Answer: {response}")

if __name__ == "__main__":
    # In a real scenario, we'd pass a path to a trained checkpoint
    inf = NurInference()

    print("="*60)
    print("NUR v1.5 - Cybersecurity Assistant (Agentic Mode)")
    print("="*60)

    inf.chat("Scan the server at 10.0.0.5 and report findings.")

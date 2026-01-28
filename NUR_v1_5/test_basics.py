
import unittest
import torch
import os
from NUR_v1_5.model import NURv1_5
from NUR_v1_5.config import ModelConfig
from NUR_v1_5.tokenizer_trainer import NurTokenizerV15
from NUR_v1_5.agent import NurAgent

class TestNURv15(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig(n_layer=2, n_embd=128, n_head=4) # Small for testing
        self.model = NURv1_5(self.config)
        self.tokenizer = NurTokenizerV15()
        # Mocking tokenizer for testing if file doesn't exist
        if not os.path.exists("NUR_v1_5/nur_tokenizer_v15.json"):
            # We already trained it, but just in case
            pass

    def test_model_forward(self):
        x = torch.randint(0, self.config.vocab_size, (1, 10))
        logits, loss = self.model(x)
        self.assertEqual(logits.shape, (1, 1, self.config.vocab_size))

    def test_agent_tool_execution(self):
        agent = NurAgent(self.model, self.tokenizer, device='cpu')
        obs = agent.execute_tool("nmap -F scanme.nmap.org")
        self.assertIn("Nmap scan report", obs)

        obs_bad = agent.execute_tool("rm -rf /")
        self.assertIn("Error", obs_bad)

if __name__ == "__main__":
    unittest.main()

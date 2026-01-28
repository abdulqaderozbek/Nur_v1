
import os
import glob
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors

class NurTokenizerV15:
    def __init__(self, vocab_size=50304):
        self.vocab_size = vocab_size
        self.tokenizer = Tokenizer(models.BPE())
        self.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        self.tokenizer.decoder = decoders.ByteLevel()

    def train_on_data(self, data_dir="NUR_v1_5/data"):
        """ Train the tokenizer on all .txt files in the data directory """
        files = glob.glob(os.path.join(data_dir, "*.txt"))
        if not files:
            print("No data files found to train tokenizer.")
            return

        print(f"Training tokenizer on {len(files)} files...")
        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=["<|endoftext|>", "<|padding|>", "<|thought|>", "<|action|>", "<|observation|>", "<|response|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        )
        self.tokenizer.train(files, trainer)

    def save(self, path="NUR_v1_5/nur_tokenizer_v15.json"):
        self.tokenizer.save(path)
        print(f"Tokenizer saved to {path}")

if __name__ == "__main__":
    t = NurTokenizerV15()
    t.train_on_data()
    t.save()

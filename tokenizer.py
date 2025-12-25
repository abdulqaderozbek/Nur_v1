from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors

class NurTokenizer:
    def __init__(self, vocab_size=50304):
        self.vocab_size = vocab_size
        self.tokenizer = Tokenizer(models.BPE())
        self.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        self.tokenizer.decoder = decoders.ByteLevel()
    
    def train(self, files):
        """ Train the tokenizer on a list of files """
        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=["<|endoftext|>", "<|padding|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        )
        self.tokenizer.train(files, trainer)
        
    def save(self, path):
        self.tokenizer.save(path)
        
    def load(self, path):
        self.tokenizer = Tokenizer.from_file(path)

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)
    
    def get_vocab_size(self):
        return self.tokenizer.get_vocab_size()

if __name__ == "__main__":
    # Example usage
    # tokenizer = NurTokenizer()
    # tokenizer.train(["path/to/data.txt"])
    # tokenizer.save("nur_tokenizer.json")
    pass

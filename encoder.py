from numbers import Number
import tiktoken
import torch

class CharacterEncoder:
    def __init__(self, all_text: str):
        self.chars = sorted(set(all_text))
        self.vocab_size = len(self.chars)
        self.ctoi = {c: i for i, c in enumerate(self.chars)}
        self.itoc = {i: c for c, i in self.ctoi.items()}
    
    def encode(self, text):
        return torch.tensor([self.ctoi[c] for c in text])
    def decode(self, index):
        return self.itoc[index]

class TokenEncoder:
    def __init__(self):
        self.encoding = tiktoken.get_encoding("cl100k_base")
        self.vocab_size = self.encoding.n_vocab

    def encode(self, text):
        return torch.tensor(self.encoding.encode(text))

    def decode(self, index):
        if isinstance(index, Number):
            index = [index]
        return self.encoding.decode(index)

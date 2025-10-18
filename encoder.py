from sentence_transformers import SentenceTransformer
import torch

class CharacterEncoder:
    def __init__(self, all_text: str):
        self.chars = sorted(set(all_text))
        self.vocab_size = len(self.chars)
        self.ctoi = {c: i for i, c in enumerate(self.chars)}
        self.itoc = {i: c for c, i in self.ctoi.items()}
    
    def get_embedding(self, text):
        return torch.tensor([self.ctoi[c] for c in text])

class BgeEncoder:
    def __init__(self):
        self.model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    
    def get_embedding(self, text):
        return self.model.encode(text, output_value="token_embeddings")

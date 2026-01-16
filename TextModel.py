import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from encoder import CharacterEncoder, TokenEncoder
from train_utils import Trainer

torch.manual_seed(69)

# datasets https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html#creating-a-custom-dataset-for-your-files
# lstm https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html

"""
From the article:
Lets train a 2-layer LSTM with 512 hidden nodes (approx. 3.5 million parameters),
and with dropout of 0.5 after each layer. We’ll train with batches of 100 examples
and truncated backpropagation through time of length 100 characters. With these 
settings one batch on a TITAN Z GPU takes about 0.46 seconds (this can be cut in
half with 50 character BPTT at negligible cost in performance).
"""

device = torch.device('xpu') if torch.xpu.is_available() else torch.device('cpu')
print(f"Using device: {device}")

class TextModel(nn.Module):
    """
    Let B = batch size
        L = sequence length
        H = hidden vector size
        V = vocab size (number of unique characters)
        E = embedding dimensions
    """

    def __init__(self, vocab_size, hidden_size, embedding_dim, num_layers=2, dropout=0.5):
        super(TextModel, self).__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, embedding_dim) # (B,L) -> (B,L,E)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout) # (B,L,E) -> (B,L,H)
        self.fc = nn.Linear(hidden_size, vocab_size) # (B,H) -> (B,E)

    def forward(self, input, hidden): # input (B,L) (B, H)
        embedded = self.embedding(input)
        lstm_out, hidden = self.lstm(embedded, hidden) # lstm_out (B,L,H)
        output = self.fc(lstm_out[:, -1, :]) # (B,V)
        return output, hidden

    def init_hidden(self):
        return (torch.zeros(1, 1, self.hidden_size),
                torch.zeros(1, 1, self.hidden_size))
    
    def generate_text(self, encoder, prime_str='The mystery began', length=500, temperature=0.8, device='cpu'):
        self.eval()  # Set the model to evaluation mode
        generated_text = prime_str
        prime_encoded = encoder.encode(prime_str).unsqueeze(0).to(device)
        with torch.no_grad():
            # "Warm up" the hidden state with the prime string
            hidden = None # Let the model initialize its hidden state
            output, hidden = self.forward(prime_encoded, hidden)

            # The last token of the prime string is the first input for generation
            last_token = prime_encoded[0][-1].unsqueeze(0).unsqueeze(0)
        
            # Generate text character by character
            for _ in range(length):
                output, hidden = self.forward(last_token, hidden)
                # Apply temperature to logits
                output_dist = output.data.view(-1).div(temperature).exp()
                # Sample from the probability distribution
                top_i = torch.multinomial(output_dist, 1)[0]
                predicted_char = encoder.decode(top_i.item())
                generated_text += predicted_char
                last_token = torch.tensor([[top_i]], dtype=torch.long, device=device)

        return generated_text

class TextCharacterDataset(Dataset):
    def __init__(self, filepath: str, seq_len: int):
        self.filepath = filepath
        self.seq_len = seq_len
        with open(filepath, 'r') as file:
            self.text = file.read()
        self.char_enc = CharacterEncoder(self.text)

    def __len__(self):
        return len(self.text) - self.seq_len

    def __getitem__(self, idx):
        string = self.text[idx:idx + self.seq_len]
        char = self.text[idx+self.seq_len]
        x = self.char_enc.encode(string) 
        y = self.char_enc.encode(char)
        return x, y

class TextTokenDataset(Dataset):
    def __init__(self, filepath: str, seq_len: int):
        self.filepath = filepath
        self.seq_len = seq_len
        with open(filepath, 'r') as file:
            self.text = file.read()
        self.token_enc = TokenEncoder()
        self.tokens = self.token_enc.encode(self.text)

    def __len__(self):
        return len(self.tokens) - self.seq_len

    def __getitem__(self, idx):
        x = self.tokens[idx:idx + self.seq_len]
        y = self.tokens[idx+self.seq_len]
        return x, y

def get_train_test_dataloaders(dataset, train_fraction: float, batch_size: int):
    train_size = int(train_fraction * len(dataset))
    test_size = len(dataset) - train_size
    train, test = random_split(dataset, [train_size, test_size])
    return DataLoader(train, batch_size=batch_size, shuffle=True), DataLoader(test, batch_size=batch_size, shuffle=True)
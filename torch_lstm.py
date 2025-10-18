import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from encoder import CharacterEncoder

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

class CharacterModel(nn.Module):
    """
    Let B = batch size
        L = sequence length
        H = hidden vector size
        V = vocab size (number of unique characters)
        E = embedding dimensions
    """

    def __init__(self, vocab_size, hidden_size, embedding_dim, num_layers=2, dropout=0.5):
        super(CharacterModel, self).__init__()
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

class TextDataset(Dataset):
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
        x = self.char_enc.get_embedding(string) 
        y = self.char_enc.get_embedding(char)
        return x, y

def get_train_test_dataloaders(dataset, train_fraction: float, batch_size: int):
    train_size = int(train_fraction * len(dataset))
    test_size = len(dataset) - train_size
    train, test = random_split(dataset, [train_size, test_size])
    return DataLoader(train, batch_size=batch_size, shuffle=True), DataLoader(test, batch_size=batch_size, shuffle=True)

def main():
    seq_len = 128
    batch_size = 100
    epochs = 10
    hidden_dim = 512
    embedding_dim = 64
    max_norm = 1.0

    
    print('loading dataset')
    dataset = TextDataset('texts/christie/combined.txt', seq_len)
    model = CharacterModel(dataset.char_enc.vocab_size, hidden_dim, embedding_dim).to(device)
    
    train_loader, test_loader = get_train_test_dataloaders(dataset, 0.8, batch_size)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    batches = round(len(dataset) / batch_size)
    print(f'Dataset: {len(dataset)}, batch size: {batch_size}, batches per epoch: {batches}')

    # model.load_state_dict(torch.load('saves/model1', weights_only=True))
    # print(generate_text(model, dataset.char_enc, device='xpu', length=1000, prime_str='Who is Sanidhya?'))

    for e in range(epochs):
        print(f'EPOCH {e}')
        model.train()
        for i, (X, y) in enumerate(train_loader):
            X = X.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            h_0 = torch.zeros(2, X.shape[0], hidden_dim, device=device)
            c_0 = torch.zeros(2, X.shape[0], hidden_dim, device=device)
            pred, hidden = model(X, (h_0, c_0))
            
            loss = loss_fn(pred, y.reshape([-1]))
            print(f'    ({i}/{batches}) loss: {round(loss.mean().item(), 5)}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            optimizer.step()

            if i % 30 == 0:
                print('saving model')
                torch.save(model.state_dict(), 'saves/model2')
        # testing
        model.eval()
        for i, (X, y) in enumerate(train_loader):
            X = X.to(device)
            y = y.to(device)
            h_0 = torch.zeros(2, X.shape[0], hidden_dim, device=device)
            c_0 = torch.zeros(2, X.shape[0], hidden_dim, device=device)
            pred, hidden = model(X, (h_0, c_0))
            print((y == torch.argmax(pred)).to_numpy().count_values())


def generate_text(model, char_encoder, prime_str='The mystery began', length=500, temperature=0.8, device='cpu'):
    model.eval()  # Set the model to evaluation mode
    generated_text = prime_str
    
    with torch.no_grad():
        # "Warm up" the hidden state with the prime string
        hidden = None # Let the model initialize its hidden state
        for char in prime_str:
            input_tensor = char_encoder.get_embedding(char).unsqueeze(0).to(device)
            output, hidden = model(input_tensor, hidden)
        
        # The last character of the prime string is the first input for generation
        last_char = prime_str[-1]
        input_tensor = char_encoder.get_embedding(last_char).unsqueeze(0).to(device)

        # Generate text character by character
        for _ in range(length):
            output, hidden = model(input_tensor, hidden)
            # Apply temperature to logits
            output_dist = output.data.view(-1).div(temperature).exp()
            # Sample from the probability distribution
            top_i = torch.multinomial(output_dist, 1)[0]
            # Get the predicted character
            predicted_char = char_encoder.itoc[top_i.item()]
            generated_text += predicted_char
            # Use the predicted character as the next input
            input_tensor = torch.tensor([[top_i]], dtype=torch.long, device=device)

    return generated_text

if __name__ == '__main__':
    main()
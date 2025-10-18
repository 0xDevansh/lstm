import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random
import torchviz
import matplotlib.pyplot as plt

# init a matrix with weighted init values
def glorot_init(shape, requires_grad=False): # n = number of neurons
        n_avg = (shape[0] + shape[1]) / 2
        sigma = math.sqrt(1 / n_avg)
        return torch.randn(shape, requires_grad=requires_grad) * sigma

class RNN(nn.Module):
    def __init__(self, x_size, h_size):
        super(RNN, self).__init__()
        self.x_size = x_size
        self.h_size = h_size

        self.W_hh = nn.Parameter(torch.randn(h_size, h_size))
        self.W_xh = nn.Parameter(torch.randn(h_size, x_size))
        self.W_hy = nn.Parameter(torch.randn(x_size, h_size))
        self.b_h = nn.Parameter(torch.randn(h_size, 1))
        self.b_y = nn.Parameter(torch.randn(x_size, 1))
        self.init_params()

    def init_params(self):
        for param in self.parameters().values():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)


    def parameters(self):
        return { 'W_hh': self.W_hh, 'W_xh': self.W_xh, 'W_hy': self.W_hy, 'b_h': self.b_h, 'b_y': self.b_y }

    def retain_grad(self):
        for param in self.parameters().values():
            param.retain_grad()
    
    def zero_grad(self):
        for param in self.parameters().values():
            if param.grad is not None:
                param.grad.zero_()
    
    def forward(self, h_tm1, x_t):
        h_t = F.tanh(self.W_hh @ h_tm1 + self.W_xh @ x_t + self.b_h)
        y_t = self.W_hy @ h_t + self.b_y
        return h_t, y_t
    
    def train_batch(self, X, lr=0.01): # X: (seq_len, x_size)
        loss = torch.zeros([1])
        [seq_len, x_size] = X.shape
        # for every time step t, X[t+1] is the prediction target
        h_tminus1 = torch.zeros([self.h_size, 1])
        for t in range(X.shape[0] - 1):
            x_t = X[t].reshape([-1, 1])
            y_t = X[t+1].reshape([-1,1])
            h_t, y_pred_t = self.forward(h_tminus1, x_t)
            h_tminus1 = h_t.detach()
            loss_t = F.cross_entropy(y_pred_t, y_t)
            loss += loss_t
        
        self.zero_grad()
        loss.backward()
        # torchviz.make_dot(loss).render('graph')
        with torch.no_grad():
            for p in self.parameters().values():
                if p.grad is None:
                    print('grad is None!')
                    continue
                p -= p.grad * lr
        return loss.item()

def get_chars(text):
    chars = sorted(set(text))
    ctoi = {c: i for i, c in enumerate(chars)}
    itoc = {i:c for i, c in ctoi.items()}
    return chars, ctoi, itoc

def vectorize_char(c, x_size, ctoi):
    v = torch.zeros([x_size, 1])
    v[ctoi[c]] = 1
    return v

def vectorize_text(text, x_size, ctoi): # returns (seq_len, x_size)
    return torch.stack([vectorize_char(c, x_size, ctoi) for c in text]).reshape(-1, x_size)

with open('texts/christie/styles.txt') as file:
    text = file.read()

# s_len = 100
# print(len(text))
# training_range = 100000
# training_text = text[:training_range]
# chars, ctoi, itoc = get_chars(training_text)
# x_size = len(chars)
# h_size = 256

# model = RNN(x_size, h_size, s_len)
# loss_fn = nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(model.parameters().values(), lr=0.01)

def train_model(model, x, optimizer, loss_fn, batch_size, n_epochs):
    for e in range(n_epochs):
        h_prev = torch.zeros(model.h_size, 1)
        batches = [x[i:i+batch_size] for i in range(0, len(x), batch_size)]
        epoch_loss = 0
        for i, x in enumerate(batches):
            total_loss = 0

            for t in range(x.shape[0] - 1):
                x_t = x[t].reshape([-1, 1])
                h_prev, y_pred = model(h_prev, x_t)
                h_prev = h_prev.detach()
                total_loss += loss_fn(y_pred, x[t+1].reshape([-1, 1])) / batch_size
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            epoch_loss += total_loss.item()
            if i % 100 == 0:
                print(f"    batch {i+1}/{len(batches)}, Loss: {total_loss.item()}")

        print(f"Epoch {e+1}, Loss: {epoch_loss / len(batches)}")

# train on sine wave data
s_len = 100
X = torch.linspace(0, 100*math.pi, steps=1000)
Y = 5 * torch.sin(X)
model = RNN(1, 5)
loss_fn = nn.MSELoss()

optimizer = torch.optim.Adam(model.parameters().values(), lr=1)
train_model(model, X, optimizer, loss_fn, 100, 300)
# optimizer.lr = 0.1
# train_model(model, X, optimizer, loss_fn, 100, 500)
# optimizer.lr = 0.01
# train_model(model, X, optimizer, loss_fn, 100, 500)

# inference
points = []
h = torch.zeros([5,1])
for i in range(1000):
    h, x = model(h, torch.tensor([0.0]).reshape(1))
    print(h.shape, x.shape)
    points.append(x.item())
plt.plot(points)
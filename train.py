from TextModel import TextCharacterDataset, TextTokenDataset, TextModel, get_train_test_dataloaders
from train_utils import Trainer
import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device('xpu' if torch.xpu.is_available() else 'cpu')

def train_character_model():
    run_name = 'model5'
    seq_len = 128
    batch_size = 100
    epochs = 10
    hidden_dim = 512
    embedding_dim = 64
    max_norm = 1.0


    print('loading dataset')
    dataset = TextCharacterDataset('texts/christie/styles.txt', seq_len)
    model = TextModel(dataset.char_enc.vocab_size, hidden_dim, embedding_dim).to(device)
    trainer = Trainer(run_name, model, 'saves', 'runs', {'seq_len': seq_len, 'batch_size': batch_size, 'hidden_dim': hidden_dim, 'embedding_dim': embedding_dim})
    model, last_epoch = trainer.restore_training()

    train_loader, test_loader = get_train_test_dataloaders(dataset, 0.8, batch_size)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    batches = round(len(dataset) / batch_size)
    print(f'Dataset: {len(dataset)}, batch size: {batch_size}, batches per epoch: {batches}')

    for e in range(last_epoch, last_epoch + epochs):
        print(f'EPOCH {e}')
        model.train()
        train_loss = 0
        for i, (X, y) in enumerate(train_loader):
            X = X.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            h_0 = torch.zeros(2, X.shape[0], hidden_dim, device=device)
            c_0 = torch.zeros(2, X.shape[0], hidden_dim, device=device)
            pred, hidden = model(X, (h_0, c_0))
            
            loss = loss_fn(pred, y.reshape([-1]))
            train_loss += loss.mean().item() / len(train_loader)
            print(f'    ({i}/{batches}) loss: {round(loss.mean().item(), 5)}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            optimizer.step()

            if i % 100 == 0 and i != 0:
                print('saving model')
                trainer.save_model(model)
                print('inference')
                print(model.generate_text(dataset.char_enc, device='xpu', length=100, prime_str='It was a dark day'))

        
        # testing
        model.eval()
        num_test_batches = len(test_loader)
        n_correct = 0
        n_total = len(test_loader.dataset)
        test_loss = 0.0
        for i, (X, y) in enumerate(test_loader):
            X = X.to(device)
            y = y.to(device)
            h_0 = torch.zeros(2, X.shape[0], hidden_dim, device=device)
            c_0 = torch.zeros(2, X.shape[0], hidden_dim, device=device)
            pred, hidden = model(X, (h_0, c_0))
            n_correct += (y == torch.argmax(pred)).sum().item()
            loss = loss_fn(pred, y.reshape([-1]))
            test_loss += loss.mean().item() / num_test_batches
        
        test_accuracy = n_correct / n_total
        print(f'Accuracy: {round(test_accuracy * 100, 2)}% ({n_correct}/{n_total})')
        trainer.end_epoch(e, train_loss, test_loss, test_accuracy)

def train_token_model():
    run_name = 'token_model0'
    seq_len = 128
    batch_size = 100
    epochs = 10
    hidden_dim = 512
    embedding_dim = 64
    max_norm = 1.0


    print('loading dataset')
    dataset = TextTokenDataset('texts/christie/styles.txt', seq_len)
    model = TextModel(dataset.token_enc.vocab_size, hidden_dim, embedding_dim).to(device)
    trainer = Trainer(run_name, model, 'saves', 'runs', {'seq_len': seq_len, 'batch_size': batch_size, 'hidden_dim': hidden_dim, 'embedding_dim': embedding_dim})
    model, last_epoch = trainer.restore_training()

    train_loader, test_loader = get_train_test_dataloaders(dataset, 0.8, batch_size)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    batches = round(len(dataset) / batch_size)
    print(f'Dataset: {len(dataset)}, batch size: {batch_size}, batches per epoch: {batches}')

    for e in range(last_epoch, last_epoch + epochs):
        print(f'EPOCH {e}')
        model.train()
        train_loss = 0
        for i, (X, y) in enumerate(train_loader):
            X = X.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            h_0 = torch.zeros(2, X.shape[0], hidden_dim, device=device)
            c_0 = torch.zeros(2, X.shape[0], hidden_dim, device=device)
            pred, hidden = model(X, (h_0, c_0))
            
            loss = loss_fn(pred, y.reshape([-1]))
            train_loss += loss.mean().item() / len(train_loader)
            if i%10 == 0:print(f'    ({i}/{batches}) loss: {round(loss.mean().item(), 5)}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            optimizer.step()

            if i % 100 == 0 and i != 0:
                print('saving model')
                trainer.save_model(model)
                print('inference')
                print(model.generate_text(dataset.token_enc, device='xpu', length=100, prime_str='It was a dark day'))

        
        # testing
        model.eval()
        num_test_batches = len(test_loader)
        n_correct = 0
        n_total = len(test_loader.dataset)
        test_loss = 0.0
        for i, (X, y) in enumerate(test_loader):
            X = X.to(device)
            y = y.to(device)
            h_0 = torch.zeros(2, X.shape[0], hidden_dim, device=device)
            c_0 = torch.zeros(2, X.shape[0], hidden_dim, device=device)
            pred, hidden = model(X, (h_0, c_0))
            n_correct += (y == torch.argmax(pred)).sum().item()
            loss = loss_fn(pred, y.reshape([-1]))
            test_loss += loss.mean().item() / num_test_batches
        
        test_accuracy = n_correct / n_total
        print(f'Accuracy: {round(test_accuracy * 100, 2)}% ({n_correct}/{n_total})')
        trainer.end_epoch(e, train_loss, test_loss, test_accuracy)

def inference(run_name, type='token'):
    seq_len = 128
    batch_size = 100
    hidden_dim = 512
    embedding_dim = 64

    dataset = TextTokenDataset('texts/christie/styles.txt', seq_len) if type=='token' else TextCharacterDataset('texts/christie/styles.txt', seq_len)
    enc = dataset.token_enc if type=='token' else dataset.char_enc

    model = TextModel(enc.vocab_size, hidden_dim, embedding_dim).to(device)
    model.load_state_dict(torch.load(f'saves/{run_name}', weights_only=True))

    total_params = sum(p.numel() for p in model.parameters())
    print(f'{total_params} parameters')

    print(model.generate_text(enc, device='xpu', length=500, prime_str='M. Poirot', temperature=0.6))

if __name__ == '__main__':

    inference('token_model0', 'token')
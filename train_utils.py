import torch
import os.path as path
import pandas as pd
import json

class Trainer:
    # runs data: epoch, train_loss, test_loss, test_accuracy
    def __init__(self, run_name, model, saves_folder, runs_folder, metadata):
        self.run_name = run_name
        self.saves_folder = saves_folder
        self.runs_folder = runs_folder
        self.model = model
        self.metadata = metadata
        
        # if data exists, make sure metadata is the same as saved
        json_path = path.join(self.runs_folder, self.run_name + '.json')
        if path.exists(json_path):
            with open(json_path, 'r') as f:
                saved_metadata = json.load(f)
            if saved_metadata != self.metadata:
                raise ValueError('Metadata does not match saved run data. Consider creating a new run.')
        else:
            with open(json_path, 'w') as f:
                json.dump(metadata, f)

    def restore_training(self):
        last_epoch = 0
        if path.exists(path.join(self.saves_folder, self.run_name)) and path.exists(path.join(self.runs_folder, self.run_name + '.csv')):
            print('FOUND PATH', path.join(self.saves_folder, self.run_name))
            self.model.load_state_dict(torch.load(path.join(self.saves_folder, self.run_name), weights_only=True))
            # load run data
            csv_path = path.join(self.runs_folder, self.run_name + '.csv')
            runs = pd.read_csv(csv_path)
            last_epoch = int(runs.iloc[-1,0] + 1)
        return (self.model, last_epoch)
    
    def save_model(self, new_model):
        self.model = new_model
        torch.save(self.model.state_dict(), path.join(self.saves_folder, self.run_name))
    
    def end_epoch(self, epoch, train_loss, test_loss, test_accuracy):
        csv_path = path.join(self.runs_folder, self.run_name + '.csv')
        run_data = pd.DataFrame({
            'epoch': [epoch],
            'train_loss': [train_loss],
            'test_loss': [test_loss],
            'test_accuracy': [test_accuracy]
        })
        if path.exists(csv_path):
            run_data.to_csv(csv_path, mode='a', header=False, index=False)
        else:
            run_data.to_csv(csv_path, index=False)
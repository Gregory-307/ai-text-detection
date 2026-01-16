import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler
from torch.nn.utils.rnn import pad_sequence

import pandas as pd
import numpy as np
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import BertModel

from sklearn.metrics import classification_report
from sklearn.metrics import classification_report, precision_recall_fscore_support

import dask.dataframe as dd
from dask.diagnostics import ProgressBar
from dask_ml.model_selection import train_test_split
import spacy
import json
import random

nlp = spacy.load("en_core_web_sm")

if torch.cuda.is_available():
    print("CUDA available. Using GPU.")
else:
    print("CUDA not available. Using CPU.")

print("cuDNN Enabled:", torch.backends.cudnn.enabled)
global device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')




def custom_collate(batch):
    # Separate the dictionary into lists
    input_ids = [item['input_ids'] for item in batch]
    attention_masks = [item['attention_mask'] for item in batch]
    labels = [item['labels'] for item in batch]
    numerical_features = [item['numerical_features'] for item in batch]

    # Pad sequences so they are all the same length
    input_ids = pad_sequence(input_ids, batch_first=True, padding_value=0)
    attention_masks = pad_sequence(attention_masks, batch_first=True, padding_value=0)

    # Convert lists of tensors to a single tensor
    labels = torch.stack(labels)
    numerical_features = torch.stack(numerical_features)

    return {
        'input_ids': input_ids,
        'attention_mask': attention_masks,
        'labels': labels,
        'numerical_features': numerical_features
    }

def evaluate_model(model, test_loader, device, loss_fn):
    model.eval()
    total_val_loss = 0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            numerical_features = batch['numerical_features'].to(device)
            labels = batch['labels'].float().to(device)

            logits = model(input_ids, attention_mask, numerical_features).squeeze()
            loss = loss_fn(logits, labels)
            total_val_loss += loss.item()

            # Convert logits to predictions
            predictions = torch.sigmoid(logits)  # Use sigmoid for binary classification logits to probabilities
            predicted_labels = (predictions > 0.5).long()
            all_predictions.extend(predicted_labels.to('cpu').numpy())
            all_labels.extend(labels.to('cpu').numpy())

    average_loss = total_val_loss / len(test_loader)

    # Calculate precision, recall, and F1-score
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_predictions, average='binary')

    # Generate a full classification report
    full_report = classification_report(all_labels, all_predictions, target_names=['Human', 'AI'])

    # Print the classification report
    print(full_report)

    # Optionally, return the loss and the computed metrics
    return {
        'loss': average_loss,
        'precision': precision,
        'recall': recall,
        'F1': f1
    }

class EarlyStopping:
    def __init__(self, patience=1, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 3
            verbose (bool): If True, prints a message for each validation loss improvement. 
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                            Default: 0
            path (str): Path for the checkpoint to be saved to.
                            Default: 'checkpoint.pt'
            trace_func (function): trace print function.
                            Default: print
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        """Saves model when validation loss decrease."""
        if self.verbose:
            self.trace_func(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, data, tokenizer, max_len, device):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.device = device

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        text = item['text']
        features = item['features']
        label = item['label']

        if isinstance(features, str):
            features = json.loads(features)

        feature_text = f"{features['adverbs']} {features['adjectives']}"

        main_text_max_len = self.max_len - 112 # 512 - 400
        feature_text_max_len = 112 

        # Encode each component separately
        encoding_text = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=main_text_max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        ).to(self.device)

        # Combine adverbs and adjectives
        encoding_features = self.tokenizer.encode_plus(
            feature_text,
            add_special_tokens=False,
            max_length=feature_text_max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        ).to(self.device)

        # Concatenate input_ids and attention_mask from both encodings
        input_ids = torch.cat((encoding_text['input_ids'], encoding_features['input_ids']), dim=-1).squeeze()
        attention_mask = torch.cat((encoding_text['attention_mask'], encoding_features['attention_mask']), dim=-1).squeeze()

        # Store the numerical features separately
        avg_sentence_length = torch.tensor(features['avg_sentence_length'], dtype=torch.float).unsqueeze(0)
        sentence_length_variability = torch.tensor(features['sentence_length_variability'], dtype=torch.float).unsqueeze(0)
        numerical_features = torch.cat((avg_sentence_length, sentence_length_variability), dim=0)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': torch.tensor(label, dtype=torch.long).to(self.device),
            'numerical_features': numerical_features
        }

class CustomBertModel(nn.Module):
    def __init__(self, bert_model_name, numerical_feature_size, device):
        super(CustomBertModel, self).__init__()
        self.bert = BertModel.from_pretrained(bert_model_name).to(device)
        self.fc = nn.Linear(self.bert.config.hidden_size + numerical_feature_size, 1).to(device)  # Adjust output size based on your task

    def forward(self, input_ids, attention_mask, numerical_features):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs[1]
        # Concatenate the pooled output with numerical features
        combined_output = torch.cat((pooled_output, numerical_features), dim=1)
        logits = self.fc(combined_output)
        return logits



def load_and_prepare_data(file_path, n):
    """Load the entire JSON file and randomly sample n entries."""
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)  # Load the entire JSON array into memory

    # If n is greater than the length of the data, return all data
    if n >= len(data):
        return data

    # Randomly sample n items from the data
    sampled_data = random.sample(data, n)
    return sampled_data



if __name__ == "__main__":
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = CustomBertModel('bert-base-uncased', numerical_feature_size=2, device=device)
    model.to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    loss_fn.to(device)
    optimizer = AdamW(model.parameters(), lr=3e-5)
    early_stopping = EarlyStopping(patience=3, verbose=True, path='model_checkpoint.pt')
    scaler = GradScaler()
    
    for epoch in range(50):  # Increased the number of epochs for potential longer training
        print(f"Loading data for epoch {epoch+1}...")
        data_human = load_and_prepare_data('output_ai.json', 250)
        data_ai = load_and_prepare_data('output_human.json', 250)

        combined_data = data_human + data_ai
        # Splitting the combined data into training and testing sets
        train_data, test_data = train_test_split(combined_data, test_size=0.2, shuffle=True)

        train_dataset = CustomDataset(train_data, tokenizer, 512,device=device)
        test_dataset = CustomDataset(test_data, tokenizer, 512,device=device)


        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=False, collate_fn=custom_collate, num_workers=4)
        test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, collate_fn=custom_collate, num_workers=4)


        # Training process
        model.train()
        total_loss = 0
        batch_count = 0
        for batch in train_loader:
            try:
                batch_count+=1
                print(f"Batch {batch_count} of {len(train_loader)}")
                
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                numerical_features = batch['numerical_features'].to(device)
                labels = batch['labels'].float().to(device)

                optimizer.zero_grad()
                with autocast():
                    logits = model(input_ids, attention_mask, numerical_features).squeeze()
                    loss = loss_fn(logits, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.item()
            except Exception as e:
                print(f"Error in batch {batch_count}: {e}")

        print(f'Average training loss: {total_loss / len(train_loader):.4f}')

        # Early stopping check based on validation metrics
        eval_metrics = evaluate_model(model, test_loader, device, loss_fn)
        val_loss = eval_metrics['loss']  # This now contains the average validation loss
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered.")
            break

    # Further code for evaluation and saving the model



# # Main execution
# if __name__ == "__main__":

#     early_stopping = EarlyStopping(patience=3, verbose=True, path='model_checkpoint.pt')

#     # Load and prepare data
#     df = load_and_label_data(r'HC3\all.jsonl')
#     train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)
#     print(f"Data loaded. Starting training with {len(df)} samples.")
#     tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
#     train_dataset = TextDataset(train_df['text'].tolist(), train_df['label'].tolist(), tokenizer, max_len=512)
#     test_dataset = TextDataset(test_df['text'].tolist(), test_df['label'].tolist(), tokenizer, max_len=512)

#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=4)

#     # Model setup
#     print("Loading BERT model...")
#     model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
#     print("BERT model loaded.")

#     print("Setting up optimizer...")
#     optimizer = AdamW(model.parameters(), lr=3e-5)
#     print("Optimizer set.")
    
#     # Training loop
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     model = model.to(device)
#     model.train()

#     for epoch in range(50):  # Increased the number of epochs for potential longer training
#         model.train()
#         total_loss = 0
#         for batch in train_loader:
#             optimizer.zero_grad()
#             input_ids = batch['input_ids'].to(device)
#             attention_mask = batch['attention_mask'].to(device)
#             labels = batch['labels'].to(device)
#             outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
#             loss = outputs.loss
#             loss.backward()
#             optimizer.step()
#             total_loss += loss.item()

#         avg_train_loss = total_loss / len(train_loader)
#         print(f'Epoch {epoch+1}, Training Loss: {avg_train_loss:.4f}')

#         # Evaluation
#         val_loss = 0
#         model.eval()
#         all_predictions, all_true_labels = [], []
#         with torch.no_grad():
#             for batch in test_loader:
#                 input_ids = batch['input_ids'].to(device)
#                 attention_mask = batch['attention_mask'].to(device)
#                 labels = batch['labels'].to(device)
#                 outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
#                 logits = outputs.logits
#                 predictions = torch.argmax(logits, dim=-1)
#                 all_predictions.extend(predictions.cpu().numpy())
#                 all_true_labels.extend(labels.cpu().numpy())
#                 loss = outputs.loss
#                 val_loss += loss.item()

#         val_loss /= len(test_loader)
#         print(f'Epoch {epoch+1}, Validation Loss: {val_loss:.4f}')

#         early_stopping(val_loss, model)
#         if early_stopping.early_stop:
#             print("Early stopping")
#             break

#     # Classification report
#     print(classification_report(all_true_labels, all_predictions))

#     # Save the model
#     model.save_pretrained('saved_model')

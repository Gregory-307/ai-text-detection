import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler
import pandas as pd
import numpy as np
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import classification_report
import dask.dataframe as dd
from dask.diagnostics import ProgressBar
from dask_ml.model_selection import train_test_split
import spacy

nlp = spacy.load("en_core_web_sm")




from torch.cuda.amp import autocast, GradScaler

if torch.cuda.is_available():
    print("CUDA available. Using GPU.")
else:
    print("CUDA not available. Using CPU.")

print("cuDNN Enabled:", torch.backends.cudnn.enabled)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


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



def extract_features(texts):
    features = []
    for doc in nlp.pipe(texts, disable=["ner", "parser"]):
        doc_features = []
        for token in doc:
            token_features = {
                'text': token.text,
                'lemma': token.lemma_,
                'pos': token.pos_,
                'is_capitalized': token.text[0].isupper(),
                'is_alpha': token.is_alpha,
                'is_stop': token.is_stop
            }
            doc_features.append(token_features)
        features.append(doc_features)
    return features


# Define a PyTorch Dataset
class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len, features):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.features = features  # Assume this is precomputed and aligned with texts


    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        features = self.features[idx]
        # Ensure text is a string (important if texts can be other types)
        text = str(text)

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        feature_tensor = torch.tensor(features, dtype=torch.float)  # Assuming features are numerical

        input_ids = encoding['input_ids'].flatten()
        attention_mask = encoding['attention_mask'].flatten()

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'features': feature_tensor,
            'labels': torch.tensor(label, dtype=torch.long)
        }


# Function to load and label the data
def load_and_sample_data(file_path, sample_fraction=0.001):
    df = pd.read_csv(file_path)
    return df.sample(frac=sample_fraction)


# def load_and_label_data(filepath, sample_fraction=0.001):
#     with ProgressBar():
#         df = dd.read_json(filepath, lines=True)
#         df = df.sample(frac=sample_fraction)

#         df_human = df.explode('human_answers')
#         df_human['text'] = df_human['human_answers'].fillna('')  # Replace NaN with empty string
#         df_human['label'] = 0

#         df_ai = df.explode('chatgpt_answers')
#         df_ai['text'] = df_ai['chatgpt_answers'].fillna('')  # Replace NaN with empty string
#         df_ai['label'] = 1

#         df_combined = dd.concat([df_human[['text', 'label']], df_ai[['text', 'label']]])
#         return df_combined.compute()


def evaluate_model(model, test_loader, device):
    model.eval()
    total_val_loss = 0
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            total_val_loss += outputs.loss.item()

    return total_val_loss / len(test_loader)




if __name__ == "__main__":
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=3e-5)
    early_stopping = EarlyStopping(patience=1, verbose=True, path='model_checkpoint.pt')
    scaler = GradScaler()

    for epoch in range(50):  # Increased the number of epochs for potential longer training
        print(f"Loading data for epoch {epoch+1}...")
        df = load_and_sample_data('cleaned_data.csv', sample_fraction=0.001)
        train_df, test_df = train_test_split(df, test_size=0.2, shuffle=True)

        train_dataset = TextDataset(train_df['text'].tolist(), train_df['label'].tolist(), tokenizer, max_len=512, features=extract_features(train_df['text'].tolist()))
        test_dataset = TextDataset(test_df['text'].tolist(), test_df['label'].tolist(), tokenizer, max_len=512, features=extract_features(train_df['text'].tolist()))

        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=4, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

        # Training process
        model.train()
        total_loss = 0
        batch_count = 0
        for batch in train_loader:
            batch_count+=1
            print(f"Batch {batch_count} of {len(train_loader)}")
            
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            features = batch['features'].to(device)  # Make sure to send additional features to device
            labels = batch['labels'].to(device)

            optimizer.zero_grad()
            with autocast():
                outputs = model(input_ids, attention_mask=attention_mask, features=features, labels=labels)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

        print(f'Average training loss: {total_loss / len(train_loader):.4f}')

        # Early stopping check based on validation loss
        val_loss = evaluate_model(model, test_loader, device)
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

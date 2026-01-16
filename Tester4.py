import torch
from transformers import BertModel, BertForSequenceClassification, BertTokenizer
import torch.nn as nn
import argparse

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, precision_recall_fscore_support, classification_report
import spacy
import json
import re
import numpy as np
import pandas as pd


# Load spaCy model
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
nlp.add_pipe('sentencizer')
global device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#Preprocessing...
def clean_text(text):
    if text is None or text is np.nan or pd.isna(text):
        return None
    
    text = text.replace('\n', ' ').strip()

    replacements = [
        (r'\s+', ' '),  # Remove multiple spaces
        (r'\s+([?.!,"])', r'\1'),  # Remove space before punctuation
        (r'[^\w\s.,?!]', ''),  # Remove non-alphanumeric characters except punctuationS
    ]
    
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    
    return text


def extract_features(text):
    """ Extract adverbs and adjectives from the text and return as JSON. """
    print("Got Here")
    doc = nlp(text)
    print(doc)
    adverbs = [token.text for token in doc if token.pos_ == 'ADV']
    adjectives = [token.text for token in doc if token.pos_ == 'ADJ']
    sentence_lengths = [len(sent) for sent in doc.sents]
    avg_sentence_length = sum(sentence_lengths) / len(sentence_lengths)
    sentence_length_variability = np.std(sentence_lengths)

    features = {
        'adverbs': ' '.join(adverbs),
        'adjectives': ' '.join(adjectives),
        'avg_sentence_length': avg_sentence_length,
        'sentence_length_variability': sentence_length_variability
    }
    return json.dumps(features)

def plot_metrics(all_labels, all_predictions, predictions_proba):
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_predictions)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Human', 'AI'])
    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    plt.show()

    # ROC Curve
    fpr, tpr, thresholds = roc_curve(all_labels, [p[1] for p in predictions_proba])
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.savefig('roc_curve.png')
    plt.show()

def evaluate_model(model, test_loader, device, loss_fn):
    model.eval()
    total_val_loss = 0
    all_predictions = []
    all_labels = []
    predictions_proba = []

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
            predictions_proba.extend(predictions.to('cpu').numpy())


    average_loss = total_val_loss / len(test_loader)

    # Calculate precision, recall, and F1-score
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_predictions, average='binary')

    # Generate a full classification report
    full_report = classification_report(all_labels, all_predictions, target_names=['Human', 'AI'])

    plot_metrics(all_labels, all_predictions, predictions_proba)

    # Print the classification report
    print(full_report)

    # Optionally, return the loss and the computed metrics
    return {
        'loss': average_loss,
        'precision': precision,
        'recall': recall,
        'F1': f1
    }



class CustomBertModel(nn.Module):
    def __init__(self, bert_model_name, numerical_feature_size, device):
        super(CustomBertModel, self).__init__()
        self.bert = BertModel.from_pretrained(bert_model_name).to(device)
        self.fc = nn.Linear(self.bert.config.hidden_size + numerical_feature_size, 2).to(device)  # Adjusting to output 2 for binary classification

    def forward(self, input_ids, attention_mask, additional_features):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs[1]  # Use the pooled output
        combined_output = torch.cat((pooled_output, additional_features), dim=1)
        logits = self.fc(combined_output)
        return logits

def load_model(model_path, checkpoint_filename, device, numerical_feature_size=2):
    # Assuming the CustomBertModel class is defined elsewhere and imported
    model = CustomBertModel('bert-base-uncased', numerical_feature_size=2, device=device)
    checkpoint_path = f"{model_path}/{checkpoint_filename}"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def preprocess_text(text):
    clean_text = clean_text(text)
    if clean_text is None or clean_text is np.nan:
        print("This should be empty:", text)
        return None
    features = extract_features(clean_text)
    preprocessed = {
            'text': clean_text,
            'features': features
        }
    return preprocessed

def predict(preprocessed_data, tokenizer, model, device, max_len):
    # Assume preprocessed_data is a dictionary with 'text' and 'features' where 'features' is a JSON string or dictionary
    text = preprocessed_data['text']
    features = preprocessed_data['features']

    if isinstance(features, str):
        features = json.loads(features)  # Make sure features is a dictionary

    feature_text = f"{features['adverbs']} {features['adjectives']}"

    # Allocate length for text and feature text
    main_text_max_len = max_len - 112  # Saving space for the feature text and numerical features
    feature_text_max_len = 112 - 2     # Subtracting 2 for any additional special tokens if needed

    # Encode main text
    encoding_text = tokenizer.encode_plus(
        text,
        add_special_tokens=True,
        max_length=main_text_max_len,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    ).to(device)

    # Encode feature text (adverbs and adjectives)
    encoding_features = tokenizer.encode_plus(
        feature_text,
        add_special_tokens=False,  # No additional special tokens for features
        max_length=feature_text_max_len,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    ).to(device)

    # Concatenate input_ids and attention_mask from both encodings
    input_ids = torch.cat([encoding_text['input_ids'], encoding_features['input_ids']], dim=1).squeeze(0)
    attention_mask = torch.cat([encoding_text['attention_mask'], encoding_features['attention_mask']], dim=1).squeeze(0)

    # Prepare numerical features tensor
    avg_sentence_length = torch.tensor(features['avg_sentence_length'], dtype=torch.float).unsqueeze(0)
    sentence_length_variability = torch.tensor(features['sentence_length_variability'], dtype=torch.float).unsqueeze(0)
    numerical_features = torch.cat((avg_sentence_length, sentence_length_variability), dim=0).to(device)

    # Run model inference
    with torch.no_grad():
        logits = model(input_ids, attention_mask, numerical_features).squeeze()
        prediction = torch.argmax(logits, dim=-1)

    return 'Human-generated' if prediction.item() == 0 else 'AI-generated'


def read_text_from_file(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read()
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None
    return text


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

    parser = argparse.ArgumentParser(description="Test the model with input text or files from a directory.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-t", "--text", type=str, help="Direct text to test the model.")
    group.add_argument("-f", "--file", type=str, help="File Path.")
    
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])  # Load Spacy for text preprocessing
    model_path = r'model5'  # Adjust with the correct model directory
    model = load_model(model_path, 'model_checkpoint.pt', device)



    if args.text:
        text = args.text
        preprocessed = preprocess_text(text)
        result = predict(preprocessed, tokenizer, model, device, 512)
        print(f"The text was classified as: {result}")
    elif args.file:
        data_ai = load_and_prepare_data('output_human.json', 2500)
        data_ai = load_and_prepare_data('output_human.json', 2500)
        combined_data = data_human + data_ai

        test_dataset = CustomDataset(combined_data, tokenizer, 512,device=device)
        test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, collate_fn=custom_collate, num_workers=4)
        loss_fn = nn.CrossEntropyLoss()
        evaluate_model(model, test_loader, device, loss_fn)





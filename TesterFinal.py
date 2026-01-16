import torch
import spacy
from transformers import BertTokenizer, BertForSequenceClassification

# Load spaCy model
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
nlp.add_pipe('sentencizer')

def load_model(model_path, checkpoint_filename, device):
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
    checkpoint_path = f"{model_path}/{checkpoint_filename}"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def chunk_text(text, max_len):
    """Chunk text into manageable parts."""
    doc = nlp(text)
    complete_text = ""
    chunks = []
    
    for sent in doc.sents:
        if len(complete_text) + len(sent.text) > max_len:
            chunks.append(complete_text.strip())
            complete_text = sent.text
        else:
            complete_text += ' ' + sent.text
    
    if complete_text:
        chunks.append(complete_text.strip())
    
    return chunks

def preprocess_text(text, max_length):
    """Extract adverbs and adjectives and handle large texts."""
    doc = nlp(text)
    adverbs = ' '.join(token.text for token in doc if token.pos_ == 'ADV')
    adjectives = ' '.join(token.text for token in doc if token.pos_ == 'ADJ')
    return text, f"{adverbs} {adjectives}"

def predict(text, tokenizer, model, device, max_length=512):
    text_chunks = chunk_text(text, max_length // 2)  # Using half the max_length for text
    predictions = []

    for chunk in text_chunks:
        text, feature_text = preprocess_text(chunk, max_length)
        encoding_text = tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=max_length//2,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        encoding_features = tokenizer.encode_plus(
            feature_text,
            add_special_tokens=False,
            max_length=max_length//2,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        input_ids = torch.cat((encoding_text['input_ids'], encoding_features['input_ids']), dim=1)
        attention_mask = torch.cat((encoding_text['attention_mask'], encoding_features['attention_mask']), dim=1)

        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            prediction = torch.argmax(logits, dim=-1)
            predictions.append(prediction.item())

    # Determine the most frequent prediction across chunks
    final_prediction = max(set(predictions), key=predictions.count)
    return 'Human-generated' if final_prediction == 0 else 'AI-generated'

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model_path = r'model3'  # Directory where your model and checkpoint are saved
    model = load_model(model_path, 'model_checkpoint.pt', device)

    # Input your text
    text = input("Enter the text for testing: ")
    result = predict(text, tokenizer, model, device, 512)
    print(f"The text was classified as: {result}")

import torch
from transformers import BertTokenizer, BertForSequenceClassification
import spacy

def load_model(model_path, checkpoint_filename, device):
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
    checkpoint_path = f"{model_path}/{checkpoint_filename}"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def preprocess_text(text, nlp):
    doc = nlp(text)
    adverbs = ' '.join(token.lemma_ for token in doc if token.pos_ == 'ADV')
    adjectives = ' '.join(token.lemma_ for token in doc if token.pos_ == 'ADJ')
    processed_text = f"{text} {adverbs} {adjectives}"
    return processed_text

def predict(text, tokenizer, model, device, nlp):
    processed_text = preprocess_text(text, nlp)
    print(f"Processed text: {processed_text}")
    encoding = tokenizer.encode_plus(
        processed_text,
        add_special_tokens=True,
        max_length=512,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        print(outputs.logits)
        prediction = torch.argmax(outputs.logits, dim=-1)

    return 'Human-generated' if prediction.item() == 0 else 'AI-generated'

def read_text_from_file(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read()
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None
    return text

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])  # Load Spacy for text preprocessing
    model_path = r'model3'  # Adjust with the correct model directory
    model = load_model(model_path, 'model_checkpoint.pt', device)

    file_path = r'human_essay.txt'
    text = read_text_from_file(file_path)
    if text:
        result = predict(text, tokenizer, model, device, nlp)
        print(f"The text was classified as: {result}")

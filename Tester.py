import torch
from transformers import BertTokenizer, BertForSequenceClassification

def load_model(model_path, checkpoint_filename, device):
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
    checkpoint_path = f"{model_path}/{checkpoint_filename}"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def predict(text, tokenizer, model, device):
    encoding = tokenizer.encode_plus(
        text,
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

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model_path = r'model6'  # Directory where your model and checkpoint are saved
    model = load_model(model_path, 'model_checkpoint.pt', device)

    # Input your text
    text = input("Enter the text for testing: ")
    result = predict(text, tokenizer, model, device)
    print(f"The text was classified as: {result}")
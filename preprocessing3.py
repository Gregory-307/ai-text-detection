import spacy
import os
import json

# Load spaCy model
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
nlp.add_pipe('sentencizer')

def clean_text(text):
    """ Clean and preprocess text. """
    text = text.replace('\n', ' ').strip()
    return text

def extract_features(text):
    """ Extract adverbs and adjectives from the text and return as JSON. """
    doc = nlp(text)
    adverbs = [token.text for token in doc if token.pos_ == 'ADV']
    adjectives = [token.text for token in doc if token.pos_ == 'ADJ']
    return {'adverbs': ' '.join(adverbs), 'adjectives': ' '.join(adjectives)}

def chunk_text(text, max_length=512):
    """ Break text into chunks of a specified maximum length. """
    doc = nlp(text)
    chunks = []
    current_chunk = []
    current_length = 0
    
    for sentence in doc.sents:
        sentence_length = len(sentence.text.split())
        if current_length + sentence_length > max_length:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence.text]
            current_length = sentence_length
        else:
            current_chunk.append(sentence.text)
            current_length += sentence_length
            
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks

def process_file(filepath, label):
    """ Process a single file to extract and label text chunks. """
    with open(filepath, 'r', encoding='utf-8') as file:
        text = file.read()
    text = clean_text(text)
    chunks = chunk_text(text)
    features = [extract_features(chunk) for chunk in chunks]
    
    # Prepare data for JSON
    data = [{
        'text': chunk,
        'features': feat,
        'label': label
    } for chunk, feat in zip(chunks, features)]

    return data

def create_dataset(input_folder, output_file, label):
    """ Create dataset from a folder of text files and save as JSON. """
    all_files = [os.path.join(input_folder, f) for f in os.listdir(input_folder)]
    dataset = []
    
    for file_path in all_files:
        data = process_file(file_path, label)
        dataset.extend(data)
    
    # Save as JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2)

if __name__ == "__main__":
    input_folder_human = 'human_texts'
    input_folder_ai = 'ai_texts'
    
    create_dataset(input_folder_human, 'human_text_chunks.json', 0)
    create_dataset(input_folder_ai, 'ai_text_chunks.json', 1)

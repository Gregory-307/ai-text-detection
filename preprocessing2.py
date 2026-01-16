import dask.dataframe as dd
from dask.diagnostics import ProgressBar

import re
import spacy
import json

# Load spaCy model
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])

def clean_text(text):
    text = text.replace('\n', ' ').strip()
    text = re.sub(r'\s+([?,.!"])', r'\1', text)
    return text

def extract_features(text):
    doc = nlp(text)
    adverbs = []
    adjectives = []
    for token in doc:
        if token.pos_ == 'ADV':
            adverbs.append(token.lemma_)
        if token.pos_ == 'ADJ':
            adjectives.append(token.lemma_)
    
    aggregated_features = {
        'adverbs': ' '.join(adverbs),
        'adjectives': ' '.join(adjectives)
    }
    return json.dumps(aggregated_features)

def preprocess_and_save(filepath, output_file='cleaned_data_sample.csv', sample_fraction=0.1):
    with ProgressBar():
        df = dd.read_json(filepath, lines=True)
        df = df.sample(frac=sample_fraction)  # Randomly sample a fraction of the data

        # Process human and AI answers
        df_human = df.explode('human_answers')
        df_human['text'] = df_human['human_answers'].fillna('').astype(str).map(clean_text)
        df_human['features'] = df_human['text'].map(extract_features)
        df_human = df_human.dropna(subset=['text', 'features'])
        df_human['label'] = 0

        df_ai = df.explode('chatgpt_answers')
        df_ai['text'] = df_ai['chatgpt_answers'].fillna('').astype(str).map(clean_text)
        df_ai['features'] = df_ai['text'].map(extract_features)
        df_ai = df_ai.dropna(subset=['text', 'features'])
        df_ai['label'] = 1

        # Combine and save
        df_combined = dd.concat([df_human[['text', 'features', 'label']], df_ai[['text', 'features', 'label']]])
        df_combined.compute().to_csv(output_file, index=False)

        # Debug output
        print("Sample data after processing:", df_combined.head())

if __name__ == "__main__":
    preprocess_and_save(r'HC3\all.jsonl')

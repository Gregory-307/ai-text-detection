import dask.dataframe as dd
from dask.diagnostics import ProgressBar
import pandas as pd
import re
import spacy
import json

# Load spaCy model
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])

def clean_text(text):
    text = text.replace(r'\n', ' ').strip()
    text = re.sub(r'\s+([?,.!"])', r'\1', text)
    return text

def extract_features(text):
    doc = nlp(text)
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
    return json.dumps(doc_features)  # Convert features to JSON string for storage

def preprocess_and_save(filepath, output_file='cleaned_data.csv'):
    with ProgressBar():
        df = dd.read_json(filepath, lines=True)

        # Exploding human answers
        df_human = df.explode('human_answers')
        df_human['text'] = df_human['human_answers'].fillna('').astype(str).map(clean_text)
        df_human['features'] = df_human['text'].map(extract_features)
        df_human = df_human.dropna(subset=['text', 'features'])  # Ensure no empty rows
        df_human['label'] = 0

        # Exploding AI answers
        df_ai = df.explode('chatgpt_answers')
        df_ai['text'] = df_ai['chatgpt_answers'].fillna('').astype(str).map(clean_text)
        df_ai['features'] = df_ai['text'].map(extract_features)
        df_ai = df_ai.dropna(subset=['text', 'features'])
        df_ai['label'] = 1

        # Combine and save
        df_combined = dd.concat([df_human[['text', 'features', 'label']], df_ai[['text', 'features', 'label']]])
        df_combined.compute().to_csv(output_file, index=False)

        # Debugging output
        print("Sample data after processing:", df_combined.head())

if __name__ == "__main__":
    preprocess_and_save(r'HC3\all.jsonl')

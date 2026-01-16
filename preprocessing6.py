import pandas as pd
import spacy
import json
import os
import re
from spellchecker import SpellChecker
import numpy as np

from tqdm import tqdm  # Import tqdm for the progress bar

spell = SpellChecker()

# Load spaCy model
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
nlp.add_pipe('sentencizer')

def clean_text(text):
    # Replace newlines with spaces and strip leading/trailing whitespace
    text = text.replace('\n', ' ').strip()
    
    # Remove extra spaces and correct spacing around punctuation
    text = re.sub(r'\s+', ' ', text)  # Remove multiple spaces
    text = re.sub(r'\s+([?.!,"])', r'\1', text)  # Remove space before punctuation
    text = re.sub(r'[^\w\s.,?!]','', text)

    # Correct common abbreviations and informal language
    replacements = {
        r'\bu\b': 'you',
        r'\bim\b': 'I am',
        r'\bur\b': 'your',
        r'\bidk\b': 'I don’t know',
        r'\bwanna\b': 'want to',
        r'\bgonna\b': 'going to',
        r'\bcuz\b': 'because'
    }
    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    
    # Spell check and correct words
    words = text.split()
    corrected_words = []
    misspelled = spell.unknown(words)

    
    for word in misspelled:
        if word:
            corrected_word = spell.correction(word)
            if corrected_word:
                corrected_words.append(corrected_word)
            else:
                corrected_words.append(word)

    if len(corrected_words) < 10:
        return None
    
    text = ' '.join(corrected_words)
    return text


def extract_features_batch(texts):

    docs = list(nlp.pipe(texts))
    results = []
    for doc in docs:
        adverbs = [token.text for token in doc if token.pos_ == 'ADV']
        adjectives = [token.text for token in doc if token.pos_ == 'ADJ']
        sentence_lengths = [len(sent) for sent in doc.sents]
        avg_sentence_length = sum(sentence_lengths) / len(sentence_lengths)
        sentence_length_variability = np.std(sentence_lengths)
        features = {
            'adverbs': ' '.join(adverbs),
            'adjectives': ' '.join(adjectives),
            'n_grams': dict(n_grams),
            'avg_sentence_length': avg_sentence_length,
            'sentence_length_variability': sentence_length_variability
        }
        results.append(json.dumps(features))
    return results


import csv
import numpy as np

def read_csv_with_numpy_handling_quotes(input_file):
    data_list = []

    # Open the file and read using csv.reader to handle commas within quotes correctly
    with open(input_file, 'r', encoding='utf-8') as file:
        reader = csv.reader(file, delimiter=',', quotechar='"')
        headers = next(reader)  # Skip the header row and capture it if needed
        for row in reader:
            data_list.append(row)

    # Convert the list of lists into a numpy array, specifying dtype as object if heterogeneous data is expected
    data_array = np.array(data_list, dtype='object')
    return data_array

def process_data_np(data, output_file_human, output_file_ai):
    # Gather all texts that need processing

    print("I GOT HERE")

    # Process all texts in a batch for feature extraction
    
    # Open files in write mode and write JSON array start
    with open(output_file_human, 'w', encoding='utf-8') as f_human, open(output_file_ai, 'w', encoding='utf-8') as f_ai:
        f_human.write('[\n')
        f_ai.write('[\n')
        
        # Combine the texts, features, and labels into results and write to files
        first_human_entry = True
        first_ai_entry = True
        print("I GOT HERE 2")
        for text, features, label in zip(texts, features_list, [row[1] for row in data if clean_text(row[0])]):
            json_entry = json.dumps({'text': text, 'features': features, 'label': label}, ensure_ascii=False, indent=4)
            
            if label == 0:
                if not first_human_entry:
                    f_human.write(',\n')
                f_human.write(json_entry)
                first_human_entry = False
            else:
                if not first_ai_entry:
                    f_ai.write(',\n')
                f_ai.write(json_entry)
                first_ai_entry = False

        # Write JSON array end
        f_human.write('\n]')
        f_ai.write('\n]')
  

if __name__ == "__main__":
    input_file = 'AI_Human_cropped.csv'  # Path to your CSV file
    output_dir_human = 'output_human/output_human.json'  # File path to save human text JSONs
    output_dir_ai = 'output_ai/output_ai.json'  # File path to save AI text JSONs

    data = read_csv_with_numpy_handling_quotes(input_file)
    print(data)
    process_data_np(data, output_dir_human, output_dir_ai)

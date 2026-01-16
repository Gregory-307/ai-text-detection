import json
import dask.dataframe as dd
from dask.diagnostics import ProgressBar
from dask import delayed, compute
from collections import Counter
import numpy as np
import spacy
import re
from spellchecker import SpellChecker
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

def extract_features(text):
    """ Extract adverbs and adjectives from the text and return as JSON. """
    doc = nlp(text)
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
    return json.dumps(features)



@delayed
def process_partition(partition, output_file_human, output_file_ai):
    # Open files in append mode
    with open(output_file_human, 'a', encoding='utf-8') as f_human, open(output_file_ai, 'a', encoding='utf-8') as f_ai:
        for index, row in partition.iterrows():
            text = clean_text(row[0])  # First column for text
            if text is None:
                continue
            
            features = extract_features(text)
            label = row[1]  # Second column for label
            
            data_entry = {
                'text': text,
                'features': features,
                'label': label
            }
            json_entry = json.dumps(data_entry, ensure_ascii=False, indent=4) + ',\n'
            
            if label == 0:
                f_human.write(json_entry)
            else:
                f_ai.write(json_entry)


def finalize_json(output_file):
    with open(output_file, 'rb+') as f:
        f.seek(-2, 2)  # Move to the second to last character to remove the last comma
        f.truncate()
        f.write('\n]')  # Close the JSON array

def process_data(df, output_file_human, output_file_ai):
    # Initialize JSON files
    with open(output_file_human, 'w', encoding='utf-8') as f_human, open(output_file_ai, 'w', encoding='utf-8') as f_ai:
        f_human.write('[')
        f_ai.write('[')

    # Process each partition and compute immediately (if necessary)
    # Use map_partitions to apply the function, but let's call compute() directly to enforce execution
    df.map_partitions(
        lambda part: process_partition(part, output_file_human, output_file_ai), 
        meta=object
    ).compute(scheduler='threads')  # using threads for file I/O might be more appropriate

    # Finalize JSON files
    finalize_json(output_file_human)
    finalize_json(output_file_ai)





# Example of usage
if __name__ == "__main__":
    # Assume you have a Dask DataFrame `ddf` already created and the columns are ['text', 'generated']
    input_file = 'AI_Human_cropped.csv'  # Path to your CSV file
    ddf = dd.read_csv(input_file)
    output_dir_human = 'output_human.json'  # File path for human text JSON
    output_dir_ai = 'output_ai.json'  # File path for AI text JSON
    process_data(ddf, output_dir_human, output_dir_ai)

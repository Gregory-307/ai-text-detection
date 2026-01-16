import pandas as pd
import spacy
import json
import os

# Load spaCy model
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
nlp.add_pipe('sentencizer')

def clean_text(text):
    """ Clean and preprocess text. """
    text = text.replace('\n', ' ').replace('"',"'").strip()
    return text

def extract_features(text):
    """ Extract adverbs and adjectives from the text and return as JSON. """
    doc = nlp(text)
    adverbs = [token.text for token in doc if token.pos_ == 'ADV']
    adjectives = [token.text for token in doc if token.pos_ == 'ADJ']
    return json.dumps({'adverbs': ' '.join(adverbs), 'adjectives': ' '.join(adjectives)})

def process_data(df, output_file_human, output_file_ai):
    """ Process DataFrame and save text chunks to JSON in one file per label. """
    data_human = []
    data_ai = []
    
    # Iterating over rows
    for index, row in df.iterrows():
        text = clean_text(row['article'])  # Assuming column name as 'sentence'
        features = extract_features(text)
        label = row['class']  # Assuming the column is named 'class'
        
        # Append to the appropriate list based on the label
        if label == 0:
            data_human.append({
                'text': text,
                'features': features,
                'label': label
            })
        else:
            data_ai.append({
                'text': text,
                'features': features,
                'label': label
            })
    
    # Save all human data to one JSON file
    with open(output_file_human, 'w', encoding='utf-8') as f:
        json.dump(data_human, f, indent=4)
    
    # Save all AI data to another JSON file
    with open(output_file_ai, 'w', encoding='utf-8') as f:
        json.dump(data_ai, f, indent=4)


def read_csv_and_process(input_file, output_dir_human, output_dir_ai):
    """ Read CSV file, process it, and save the output as JSON files in specified directories. """
    df = pd.read_csv(input_file)
    process_data(df, output_dir_human, output_dir_ai)

if __name__ == "__main__":
    input_file = 'article_level_data.csv'  # Path to your CSV file
    output_dir_human = 'output_human'  # Directory to save human text JSONs
    output_dir_ai = 'output_ai'  # Directory to save AI text JSONs

    read_csv_and_process(input_file, output_dir_human, output_dir_ai)

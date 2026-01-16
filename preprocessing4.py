import spacy
import json
import re
from spellchecker import SpellChecker
from tqdm import tqdm  # Import tqdm for the progress bar
import csv
import numpy as np
from dask import delayed, compute
import dask.dataframe as dd
import pandas as pd


spell = SpellChecker()

# Load spaCy model
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
nlp.add_pipe('sentencizer')

def clean_text(text):
    if text is None or text is np.nan or pd.isna(text):
        return None
    # Replace newlines with spaces and strip leading/trailing whitespace
    text = text.replace('\n', ' ').strip()

    # Correct common abbreviations and informal language
    replacements = [
        (r'\s+', ' '),  # Remove multiple spaces
        (r'\s+([?.!,"])', r'\1'),  # Remove space before punctuation
        (r'[^\w\s.,?!]', ''),  # Remove non-alphanumeric characters except punctuationS
    ]
    
    # Apply all replacements in sequence
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    # Spell check and correct words
    words = text.split()
    misspelled = spell.unknown(words)
    if len(misspelled) < 10:
        return None
    

    # for word in misspelled:
    #     if word:
    #         corrected_word = spell.correction(word)
    #         if corrected_word:
    #             corrected_words.append(corrected_word)
    #         else:
    #             corrected_words.append(word)
    # print("Here5")
    # if len(corrected_words) < 10:
    #     return None
    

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
        'avg_sentence_length': avg_sentence_length,
        'sentence_length_variability': sentence_length_variability
    }
    return json.dumps(features)


def process_partition(partition, output_file_human, output_file_ai):
    human_entries = []
    ai_entries = []
    human = 0
    ai = 0
    for row in partition.itertuples(index=False, name=None):
        text = clean_text(row[0])
        
        if text is None or text is np.nan:
            print("This should be empty:", row)
            continue
        
        label = int(row[1])
        features = extract_features(text)
        
        data_entry = {
            'text': text,
            'features': features,
            'label': label
        }
        json_entry = json.dumps(data_entry, ensure_ascii=False, indent=4) + ',\n'

        if label == 0:
            human_entries.append(json_entry)
            human+=1
            print("done a human")
        else:
            ai_entries.append(json_entry)
            ai+=1
            print("done an ai")
        
        # if human > 1000:
        #     human = 0
        #     print("Writing human entries")
        #     with open(output_file_human, 'a', encoding='utf-8') as f_human:
        #         f_human.writelines(human_entries)

        # if  ai > 1000:
        #     ai = 0
        #     print("Writing ai entries")
        #     with open(output_file_ai, 'a', encoding='utf-8') as f_ai:
        #         f_ai.writelines(ai_entries)
        

    if human_entries:
        with open(output_file_human, 'a', encoding='utf-8') as f_human:
            f_human.writelines(human_entries)
    if ai_entries:
        with open(output_file_ai, 'a', encoding='utf-8') as f_ai:
            f_ai.writelines(ai_entries)



def finalize_json(output_file):
    with open(output_file, 'rb+') as f:
        f.seek(-2, 2)  # Move to the second to last character to remove the last comma
        f.truncate()
        f.write(b'\n]')  # Close the JSON array


def read_csv_with_numpy_handling_quotes(input_file):
    data_list = []

    # Open the file and read using csv.reader to handle commas within quotes correctly
    with open(input_file, 'r', encoding='utf-8') as file:
        reader = csv.reader(file, delimiter=',', quotechar='"')
        headers = next(reader)  # Skip the header row and capture it if needed
        for i, row in enumerate(reader):
            if i > 100000:
                break
            data_list.append(row)

    # Convert the list of lists into a numpy array, specifying dtype as object if heterogeneous data is expected
    data_array = np.array(data_list, dtype='object')
    return data_array, headers

def read_and_convert_csv(input_file):
    # Read the first 50000 rows
    data_first_part = pd.read_csv(input_file, nrows=10000)
    
    # If you know the total number of rows (let's say 500000 for example), you can do:
    # total_rows = 500000  # you might need to determine this beforehand or count if not known
    # last_rows_to_read = total_rows - 50000
    # data_last_part = pd.read_csv(input_file, skiprows=range(1, last_rows_to_read), nrows=50000)
    
    # If total row count isn't known without reading:
    # Read the entire file and then split (might be memory-intensive depending on data size)
    # data_full = pd.read_csv(input_file)
    # data_last_part = data_full.tail(10000)  # Get last 50000 rows

    # Concatenate the first and last parts if needed
    # data_combined = pd.concat([data_first_part, data_last_part])

    # Convert to Dask DataFrame
    data_dask = dd.from_pandas(data_first_part, npartitions=10)

    return data_dask



if __name__ == "__main__":
    input_file = 'AI_Human.csv'  # Path to your CSV file
    output_dir_human = 'output_human_testing.json'  # Directory to save human text JSONs
    output_dir_ai = 'output_ai_testing.json'  # Directory to save AI text JSONs

    # data, headers  = read_csv_with_numpy_handling_quotes(input_file)
    # df = dd.from_array(data, columns=headers)

    df = read_and_convert_csv(input_file)

    with open(output_dir_human, 'w', encoding='utf-8') as f_human, open(output_dir_ai, 'w', encoding='utf-8') as f_ai:
        f_human.write('[')
        f_ai.write('[')

    # Process each partition
    print("Processing data")
    df.map_partitions(process_partition, output_dir_human, output_dir_ai).compute()

    
    # Compute the processes

    # Finalize JSON files
    finalize_json(output_dir_human)
    finalize_json(output_dir_ai)
    

# The user has requested to update the POS tag cheatsheet to match the professor's style.
# First, let's define the professor's POS tags based on the provided image.
import pandas as pd
# Define the new POS tags as provided in the image
professor_pos_tags = {
    "CC": "Coordinating conjunction",
    "CD": "Cardinal number",
    "DT": "Determiner",
    "EX": "Existential there",
    "FW": "Foreign word",
    "IN": "Preposition or subordinating conjunction",
    "JJ": "Adjective",
    "JJR": "Adjective, comparative",
    "JJS": "Adjective, superlative",
    "LS": "List item marker",
    "MD": "Modal",
    "NN": "Noun, singular or mass",
    "NNS": "Noun, plural",
    "NNP": "Proper noun, singular",
    "NNPS": "Proper noun, plural",
    "PDT": "Predeterminer",
    "POS": "Possessive ending",
    "PRP": "Personal pronoun",
    "PRP$": "Possessive pronoun",
    "RB": "Adverb",
    "RBR": "Adverb, comparative",
    "RBS": "Adverb, superlative",
    "RP": "Particle",
    "SYM": "Symbol",
    "TO": "to",
    "UH": "Interjection",
    "VB": "Verb, base form",
    "VBD": "Verb, past tense",
    "VBG": "Verb, gerund or present participle",
    "VBN": "Verb, past participle",
    "VBP": "Verb, non-3rd person singular present",
    "VBZ": "Verb, 3rd person singular present",
    "WDT": "Wh-determiner",
    "WP": "Wh-pronoun",
    "WP$": "Possessive wh-pronoun",
    "WRB": "Wh-adverb",
    "PU": "Punctuation"
}

# Create the updated cheatsheet data structure
updated_cheatsheet_data = {
    "POS Tag": list(professor_pos_tags.keys()),
    "Description": list(professor_pos_tags.values()),
    "Example": [
        "and, but, or, nor, for, yet, so",
        "one, two, three, 1, 2, 3, first, second, third",
        "the, a, an, this, that, these, those, any, each, every, no",
        "there is, there are",
        "les, das, el, amigo, zeitgeist",
        "in, of, to, with, on, at, from, by, about, as, into, like, through, after, over, between, out, against, during, without, under, within, along, following, across, behind, plus, except, for, near, upon",
        "green, small, large, bright, short, tall, beautiful, quick, slow",
        "greener, smaller, larger, brighter, shorter, taller, more beautiful, quicker, slower",
        "greenest, smallest, largest, brightest, shortest, tallest, most beautiful, quickest, slowest",
        "1), a), i), A), I), (1), (a), (i)",
        "can, could, shall, should, will, would, may, might, must, ought to",
        "table, dog, cat, car, happiness, information, rice, water",
        "tables, dogs, cats, cars, joys, informations, rices, waters",
        "John, London, Friday, Mars, Amazon, Google, Shakespeare",
        "Johns, Londons, Fridays, Martians, Amazons, Googles, Shakespeares",
        "all the, such a, half the, both the, quite the",
        "John's, dog's, teacher's, city's, car's",
        "I, you, he, she, it, we, they",
        "my, your, his, her, its, our, their",
        "quickly, slowly, very, quite, almost, too, just, well, often, always",
        "more quickly, more slowly, better",
        "most quickly, most slowly, best",
        "up, off, out, in, on, by, down",
        "&, %, $, @, #, +, =, <, >",
        "to go, to see, to run, to walk, to read",
        "ah, uh, oh, ouch, wow, hey, hmm",
        "go, see, run, walk, read, take, give, play, use, find",
        "went, saw, ran, walked, read, took, gave, played, used, found",
        "going, seeing, running, walking, reading, taking, giving, playing, using, finding",
        "gone, seen, run, walked, read, taken, given, played, used, found",
        "go, see, run, walk, read, take, give, play, use, find",
        "goes, sees, runs, walks, reads, takes, gives, plays, uses, finds",
        "which, what, whatever, whichever",
        "who, whom, what, which",
        "whose, whosever",
        "where, when, why, how, wherever, whenever, however",
        ". , ! , ?"
    ]
}

# Convert the updated data to a DataFrame
updated_cheatsheet_df = pd.DataFrame(updated_cheatsheet_data)

# Save the updated cheatsheet as a CSV file
updated_csv_file_path = "updated_pos_tags_cheatsheet.csv"
updated_cheatsheet_df.to_csv(updated_csv_file_path, index=False)



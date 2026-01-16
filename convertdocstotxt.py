import os
from docx import Document

def convert_docs_to_txt(source_folder):
    # Check if the source folder exists
    if not os.path.exists(source_folder):
        print("The specified folder does not exist")
        return
    
    # List all Word files in the folder
    for file in os.listdir(source_folder):
        if file.endswith(".docx"):
            file_path = os.path.join(source_folder, file)
            doc = Document(file_path)
            text = [paragraph.text for paragraph in doc.paragraphs]
            
            # Create a text file for each Word document
            new_file_path = os.path.join(source_folder, f"{os.path.splitext(file)[0]}.txt")
            with open(new_file_path, 'w', encoding='utf-8') as text_file:
                text_file.write("\n".join(text))
            print(f"Converted {file} to text.")

# Specify the folder containing the Word documents
source_folder = 'personal_data'
convert_docs_to_txt(source_folder)

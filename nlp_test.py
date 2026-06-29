import spacy

# 1. Load the English model we just downloaded
nlp = spacy.load("en_core_web_sm")

# 2. Define a sentence with some complex words and entities
text = "I have completed 2 years at Sopra Steria India, having joined the company on June 20th, 2024."

# 3. Process the text through the spaCy pipeline
doc = nlp(text)
print(doc)
print("--- Tokenization & Lemmatization ---")
# See how spaCy simplifies verbs and identifies parts of speech
for token in doc:
    print(f"Word: {token.text:<12} -> Base Form: {token.lemma_:<10} | Type: {token.pos_}")

print("\n--- Named Entity Recognition (NER) ---")
# See how spaCy automatically picks up organizations and locations
for ent in doc.ents:
    print(f"Entity found: {ent.text:<10} | Category: {ent.label_} ({spacy.explain(ent.label_)})")
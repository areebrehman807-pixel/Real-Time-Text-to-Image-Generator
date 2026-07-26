from transformers import AutoTokenizer, AutoModel

# Sample text description
text = "Pink flower with yellow center"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# Tokenize text
inputs = tokenizer(text, return_tensors="pt")

print("Tokenized Output:")
print(inputs)

# Load BERT model
model = AutoModel.from_pretrained("bert-base-uncased")

# Generate embeddings
outputs = model(**inputs)

embeddings = outputs.last_hidden_state

print("\nEmbedding Shape:")
print(embeddings.shape)
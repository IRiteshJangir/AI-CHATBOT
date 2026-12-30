
import tiktoken

# Tokenizer initialize karo
encoding = tiktoken.get_encoding("o200k_base")

text = "Artificial Intelligence is changing the world."

# Text ko tokens mein convert karna
tokens = encoding.encode(text)

# Tokens ko wapas text mein convert karna
decoded_text = encoding.decode(tokens)

print("Original Text:", text)
print("Tokens:", tokens)
print("Total Tokens:", len(tokens))
print("Decoded Text:", decoded_text)

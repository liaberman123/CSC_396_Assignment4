from transformers import AutoTokenizer, AutoModel
import torch
from collections import defaultdict
from tqdm import tqdm

# I chose the roberta model
model_name = "FacebookAI/roberta-base"

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# turn off dropout
model.eval()  

# Load dataset
dataset_path = "assignment4-dataset.txt"

sentences = []
with open(dataset_path, "r", encoding="utf8") as f:
    for line in f:
        line = line.strip()
        if line:
            sentences.append(line)

print("Loaded", len(sentences), "sentences")

# some sanity check
example = sentences[0]
print("\nSentence:", example)
print("Tokens:", tokenizer.tokenize(example))

# Collect contextual embeddings
token_vectors = defaultdict(list)

for sentence in tqdm(sentences[:50000]):  # limit for my old desktop
    inputs = tokenizer(sentence, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    hidden_states = outputs.last_hidden_state.squeeze(0)
    token_ids = inputs["input_ids"].squeeze()

    # skip special tokens <s> and </s>
    for tok_id, vec in zip(token_ids[1:-1], hidden_states[1:-1]):
        token_vectors[int(tok_id)].append(vec)

print("Collected contextual vectors for", len(token_vectors), "unique tokens")

# Average vectors -> static embeddings
static_embeddings = {
    tok_id: torch.stack(vecs).mean(dim=0)
    for tok_id, vecs in token_vectors.items()
}

print("Created", len(static_embeddings), "static embeddings")

# Saving embeddings
torch.save(static_embeddings, "roberta_static_embeddings.pt")
print("Saved to roberta_static_embeddings.pt")

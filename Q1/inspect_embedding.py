from transformers import AutoTokenizer
import torch

tokenizer = AutoTokenizer.from_pretrained("FacebookAI/roberta-base")
emb = torch.load("roberta_static_embeddings.pt")

for tok_id, vec in list(emb.items())[:5]:
    print(tokenizer.convert_ids_to_tokens(tok_id), vec[:8])

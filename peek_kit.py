import json
import numpy as np
import pandas as pd

emb = np.load("kit/embeddings/embeddings.npy")
print("embeddings.npy:", emb.shape, emb.dtype)

for f in ["kit/embeddings/index.csv", "kit/data/metadata.csv",
          "kit/vendor/splits.csv", "kit/vendor/train_log.csv"]:
    df = pd.read_csv(f)
    print(f"\n== {f}  ({len(df)} rows)")
    print(df.head(3).to_string())

animals = open("kit/vendor/train_animals.txt").read().split()
print(f"\n== train_animals.txt: {len(animals)} ids, e.g. {animals[:5]}")

print("\n== eval_output.json")
print(json.dumps(json.load(open("kit/vendor/eval_output.json")), indent=2)[:1500])
# Put the assignment kit here

Copy the three folders you received into this folder, so it looks like:

```
kit/
  vendor/       vendor code, model.pt, evaluation output, report
  data/         Cows2021 images + metadata
  embeddings/   vendor embedding for every image
```

Then set `data.source: kit` in `config.yaml` (after the loader in `src/data.py` is written in Step 1).
These files are ignored by git.

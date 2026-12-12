# Data

- `manifests/`: versioned dataset manifests (committed). Each lists its pages with SHA-256 hashes of the image and the human-verified text, a fixed train/validation/test split, and the source book hash.
- `datasets/`: the files the manifests point to (git-ignored). Create them with `scripts/build_dataset_manifest.py` from pages that a reviewer marked `verified_ground_truth` through the API.
- Verify with `scripts/verify_dataset_manifest.py data/manifests/<name>-<version>.json`.

No verified dataset exists yet: CER/WER have not been measured for any engine (audit D3).

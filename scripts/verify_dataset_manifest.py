"""Re-hash a dataset manifest's files.  python scripts/verify_dataset_manifest.py data/manifests/x-v1.json"""

import sys
from pathlib import Path

from arabic_ocr.mlops.datasets import verify_manifest

if __name__ == "__main__":
    problems = verify_manifest(Path(sys.argv[1]))
    print("OK" if not problems else "\n".join(problems))
    sys.exit(1 if problems else 0)

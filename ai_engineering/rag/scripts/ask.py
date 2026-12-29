import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ragsearch import build_pipeline

question = " ".join(sys.argv[1:]) or "How long is the warranty on a carbon frame?"
print(json.dumps(build_pipeline().ask(question), indent=2))

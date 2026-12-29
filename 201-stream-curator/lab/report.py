import json
from pathlib import Path
from collections import Counter
from lab.guard import validate

rows = json.loads(Path("run/predictions.json").read_text())
guarded = [validate(r["instruction"],r["prediction"]) for r in rows]
print(json.dumps(dict(raw_exact=sum(r["exact"] for r in rows),
                      validated_exact=sum(v["answer"]==r["output"] for r,v in zip(rows,guarded)),
                      sources=Counter(v["source"] for v in guarded)),indent=2))

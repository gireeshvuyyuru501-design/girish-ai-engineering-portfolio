"""Compare raw greedy answers from the selected and DPO checkpoints."""
import json
from pathlib import Path
import torch
from transformers import GPT2LMHeadModel


@torch.inference_mode()
def answer(model, prompt):
    ids = list(prompt.encode()[:76]) + [257]
    output = []
    for _ in range(48):
        x = torch.tensor([ids], device=model.device)
        token = model(input_ids=x, use_cache=False).logits[0, -1].argmax().item()
        if token >= 256:
            break
        ids.append(token)
        output.append(token)
    return bytes(output).decode(errors="replace")


def main():
    root = Path("run_gpu")
    rows = [json.loads(line) for line in (root / "heldout.jsonl").read_text().splitlines()]
    metrics = json.loads((root / "metrics.json").read_text())
    if not rows or len(rows) != metrics["test"]:
        raise ValueError("Missing or incomplete validation split")
    results = {}
    for folder in ("model", "dpo"):
        model = GPT2LMHeadModel.from_pretrained(root / folder, local_files_only=True).cuda().eval()
        predictions = [answer(model, row["instruction"]) for row in rows]
        exact = sum(p == r["output"] for p, r in zip(predictions, rows))
        results[folder] = dict(stage=metrics["serving_stage"] if folder == "model" else "dpo",
                               exact=exact, total=len(rows), all_exact=exact == len(rows))
    print(json.dumps(results, indent=2))
    (root / "raw_quality.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

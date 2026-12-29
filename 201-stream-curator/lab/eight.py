"""Prepare the eight reviewed prompts for an explicit choice or rule-based experiment."""
import argparse
import json
from pathlib import Path

def build(choices=None):
    # IDs follow the demo prompt list rather than machine-dependent cluster order.
    prompts = [("wind turbines",18),("invoice payments",26),("freight shipments",34),
               ("warehouse orders",43),("freight shipments",17),("freight shipments",25),
               ("freight shipments",47),("warehouse orders",18)]
    available = {json.loads(r)["instruction"] for r in Path("run/sft.jsonl").read_text().splitlines()}
    if choices is not None and (len(choices)!=8 or set(choices)-set("AB")):
        raise ValueError("eight A/B choices required")
    result = []
    for i,(domain,n) in enumerate(prompts):
        prompt = f"Summarize {domain} with {n} records and 2 exceptions."
        if prompt not in available:
            raise ValueError("demo prompt missing from SFT sample")
        full = f"{n-2} normal, 2 exceptions"
        brief = f"2 exceptions out of {n}"
        options = [full,brief] if i in (0,2,5,7) else [brief,full]
        pick = options.index(full) if choices is None else int(choices[i]=="B")
        result.append(dict(instruction=prompt,chosen=options[pick],rejected=options[1-pick],
                           source="rule" if choices is None else "reviewer"))
    return result

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--review",action="store_true")
    args = parser.parse_args()
    answers = None
    if args.review:
        import getpass
        for i,r in enumerate(build()):
            opts = [r["chosen"],r["rejected"]]
            if i not in (0,2,5,7):
                opts.reverse()
            print(i+1,r["instruction"],"A",opts[0],"B",opts[1])
        answers = getpass.getpass("Enter all eight choices privately: ").strip().upper()
    path = Path("run/reviewer.jsonl" if args.review else "run/rules.jsonl")
    path.write_text("".join(json.dumps(r)+"\n" for r in build(answers)))
    print("Wrote eight pairs to",path)

"""Fit the normal count from labeled examples, then render a fixed answer template."""
import json
from pathlib import Path
import re
import numpy as np
from sklearn.linear_model import LinearRegression
from lab.guard import PATTERN


def features(prompt):
    match = PATTERN.fullmatch(prompt)
    if not match:
        raise ValueError("expected a demo instruction")
    domain, total, exceptions = match.groups()
    return domain, int(total), int(exceptions)


def predict(prompt, model):
    domain,total,exceptions = features(prompt)
    if exceptions != model["constant_exceptions"] or not model["min"] <= total <= model["max"]:
        return None
    count = round(model["slope"]*total+model["intercept"])
    return f"{domain}: {count} normal, {exceptions} exceptions."


def main():
    def records(name):
        return [json.loads(s) for s in Path("run/"+name+".jsonl").read_text().splitlines()]
    train,test = records("sft"),records("heldout")
    columns = [features(r["instruction"]) for r in train]
    if len({x[2] for x in columns})!=1:
        raise ValueError("this baseline requires a constant exception count")
    x = np.array([c[1] for c in columns]).reshape(-1,1)
    y = [int(re.search(r": ([0-9]+) normal,",r["output"])[1]) for r in train]
    fit = LinearRegression().fit(x,y)
    model = dict(slope=float(fit.coef_[0]),intercept=float(fit.intercept_),
                 min=int(x.min()), max=int(x.max()), constant_exceptions=columns[0][2])
    Path("run/count_model.json").write_text(json.dumps(model,indent=2))
    answers = [predict(r["instruction"],model) for r in test]
    print(json.dumps(dict(train=len(train),validation=len(test),abstentions=answers.count(None),
                     exact=sum(a==r["output"] for a,r in zip(answers,test)),**model),indent=2))


if __name__=="__main__":
    main()

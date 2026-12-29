"""Train a compact byte-level causal LM offline, with a held-out prompt split."""
import argparse
import copy
import json
import random
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel
from curator import Curator
from replay import examples
from lab.features import curate

PAD, SEP, EOS = 256, 257, 258


def pack(rows, device, stage="sft"):
    x, y = [], []
    for r in rows:
        prefix = list(r["instruction"].encode()[:76])+[SEP]
        answer = list(r["output"].encode()[:48])+[EOS]
        ids = prefix+answer
        labels = ids if stage=="pretrain" else [-100]*len(prefix)+answer
        x.append(ids+[PAD]*(128-len(ids)))
        y.append(labels+[-100]*(128-len(ids)))
    return torch.tensor(x,device=device),torch.tensor(y,device=device)


def scores(model, batch):
    x,y = batch
    logits = model(input_ids=x,attention_mask=x.ne(PAD)).logits[:,:-1]
    target = y[:,1:]
    loss = F.cross_entropy(logits.transpose(1,2),target,reduction="none")
    return -loss.sum(1), loss.sum()/target.ne(-100).sum()


def pairs(rows, path):
    if path:
        records = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    else:
        records = [dict(instruction=r["instruction"],chosen=r["output"],
                        rejected=r["output"].replace("2 exceptions","9 exceptions")) for r in rows]
    if not records:
        raise ValueError("empty preference set")
    valid = {r["instruction"] for r in rows}
    for r in records:
        if r["instruction"] not in valid or not all(isinstance(r[k],str) and r[k].strip() for k in ("chosen","rejected")):
            raise ValueError("invalid pair or prompt outside selected set")
        if r["chosen"].encode()[:48] == r["rejected"].encode()[:48]:
            raise ValueError("preference answers must differ within the token window")
    return records


def run(args):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    rng = random.Random(7)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if args.gpu else "cpu"
    if args.gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    records = list(examples())
    if args.database:
        from lab.live import snapshot
        records = snapshot(args.database)
        if len(records)<104:
            raise ValueError("need 104 or more unique prompts")
    curator = Curator(gpu=args.gpu,budget=256)
    for i in range(0,len(records),15):
        snap = curator.ingest(records[i:i+15])
    unique = sorted(snap["selected"], key=lambda r:r["instruction"])
    rng.shuffle(unique)
    train, test = unique[24:],unique[:24]
    selected, audit = curate(train,args.gpu,args.encoder)
    for name,rows in [("sft",selected),("heldout",test)]:
        (out/(name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
    pref = pairs(selected,args.preferences)
    config = GPT2Config(vocab_size=259,n_positions=128,n_ctx=128,n_embd=48,n_layer=2,n_head=4,
        bos_token_id=SEP,eos_token_id=EOS,pad_token_id=PAD,use_cache=False,
        resid_pdrop=0,embd_pdrop=0,attn_pdrop=0,attn_implementation="eager")
    model = GPT2LMHeadModel(config).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    report = dict(device=device,raw=len(records),unique=len(unique),train=len(train),test=len(test),
                  selected=len(selected),preferences="supplied" if args.preferences else "synthetic",
                  parameters=sum(p.numel() for p in model.parameters()),steps_per_stage=args.steps,**audit)

    def step(loss):
        if not torch.isfinite(loss):
            raise ArithmeticError("nonfinite loss")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()

    @torch.no_grad()
    def measure(label):
        model.eval()
        report[label+"_heldout_answer_nll"] = round(scores(model,pack(test,device))[1].item(),5)
        model.train()

    measure("initial")
    for stage,rows in [("pretrain",train),("sft",selected)]:
        for _ in range(args.steps):
            step(scores(model,pack(rng.sample(rows,8),device,stage))[1])
        measure(stage)
        if stage == "pretrain":
            pretrained = copy.deepcopy(model).eval().requires_grad_(False)
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(),lr=1e-4)
    def margin(m, group):
        return scores(m,pack([dict(instruction=r["instruction"],output=r["chosen"]) for r in group],device))[0] - scores(
            m,pack([dict(instruction=r["instruction"],output=r["rejected"]) for r in group],device))[0]
    for _ in range(args.steps):
        group = rng.choices(pref,k=4)
        step(-F.logsigmoid(.1*(margin(model,group)-margin(reference,group))).mean())
    measure("dpo")
    candidates = {"pretrain":pretrained, "sft":reference, "dpo":model}
    report["serving_stage"] = min(candidates,key=lambda key: report[key+"_heldout_answer_nll"])
    model.eval().save_pretrained(out/"dpo",safe_serialization=True)
    winner = candidates[report["serving_stage"]]
    winner.eval().save_pretrained(out/"model",safe_serialization=True)
    (out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu",action="store_true")
    p.add_argument("--out",type=Path,default=Path("run"))
    p.add_argument("--steps",type=int,default=240)
    p.add_argument("--preferences",type=Path)
    p.add_argument("--encoder")
    p.add_argument("--database",type=Path)
    a = p.parse_args()
    if a.steps < 1:
        p.error("positive steps required")
    run(a)

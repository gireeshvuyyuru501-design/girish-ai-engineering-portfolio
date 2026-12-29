"""A small preference-reward experiment on two candidate completions per prompt."""
import argparse
import json
import random
from pathlib import Path
import torch
from torch import nn
from lab.train import pairs, pack, scores
from transformers import GPT2LMHeadModel

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preferences",type=Path)
    args = parser.parse_args()
    torch.manual_seed(17)
    torch.set_num_threads(1)
    selected = [json.loads(s) for s in Path("run/sft.jsonl").read_text().splitlines()]
    data = pairs(selected,args.preferences)
    if len(data)<8:
        raise ValueError("supply at least eight preference pairs")
    random.Random(17).shuffle(data)
    # Freeze the generator. Learn a reward model and train a separate reranking policy.
    base = GPT2LMHeadModel.from_pretrained("run/model",local_files_only=True).eval()
    candidates = []
    for r in data:
        candidates.extend(dict(instruction=r["instruction"],output=r[k]) for k in ("chosen","rejected"))
    batch = pack(candidates,"cpu")
    with torch.no_grad():
        x,y = batch
        mask = y.ne(-100).unsqueeze(-1)
        h = base.transformer(x,attention_mask=x.ne(256)).last_hidden_state
        features = ((h*mask).sum(1)/mask.sum(1)).reshape(len(data),2,-1)
    split = int(.8*len(data))
    reward = nn.Linear(features.shape[-1],1)
    opt = torch.optim.Adam(reward.parameters(),lr=.05)
    for _ in range(60):
        r = reward(features[:split]).squeeze(-1)
        loss = -torch.nn.functional.logsigmoid(r[:,0]-r[:,1]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    rewards = reward(features).detach().squeeze(-1)
    policy = nn.Linear(features.shape[-1],1)
    opt = torch.optim.Adam(policy.parameters(),lr=.01)
    for _ in range(60):
        dist = torch.distributions.Categorical(logits=policy(features[:split]).squeeze(-1))
        action = dist.sample()
        advantage = rewards[:split].gather(1,action[:,None]).flatten()-rewards[:split].mean(1)
        loss = -(dist.log_prob(action)*advantage+.01*dist.entropy()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    val = policy(features[split:]).squeeze(-1).detach()
    target = "run/reranker_supplied.pt" if args.preferences else "run/reranker.pt"
    torch.save(dict(policy=policy.state_dict(),reward=reward.state_dict()),target)
    print(json.dumps(dict(source="supplied" if args.preferences else "synthetic",train=split,
                      validation=len(val),preferred_selected=int((val[:,0]>val[:,1]).sum())),indent=2))

if __name__=="__main__":
    main()

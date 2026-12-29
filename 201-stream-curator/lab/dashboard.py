"""Generate a local HTML report using only aggregate metrics."""
import json
from pathlib import Path
from html import escape

def read(name):
    return json.loads(Path("run/"+name+".json").read_text())
m, q, t, g, p = map(read,["metrics","quality","tabular","guard","parity"])
rows = ""
for stage in ("initial","pretrain","sft","dpo"):
    loss = float(m[stage+"_heldout_answer_nll"])
    rows += f'<div>{stage.upper()}<span><i style="width:{min(100,100*loss/6)}%"></i></span>{loss:.4f}</div>'
page = """<!doctype html><meta charset=utf-8><title>Stream Curator | Model report</title>
<style>body{background:#101827;color:#f7fafc;font:18px system-ui;margin:54px auto;width:88%;max-width:1000px}
small,i{color:#61e1bb}h1{font-size:42px;margin:12px 0}h2{margin:30px 0 10px;font-size:22px}
section{display:flex;gap:14px;margin:24px 0}article{background:#1c2a40;padding:22px;flex:1;border-radius:12px}
b{display:block;font-size:32px}p,article{color:#bed0e6}div{display:grid;grid-template-columns:120px 1fr 90px;gap:18px;align-items:center;padding:8px 0}
span,i{height:14px;border-radius:7px;background:#27364d;display:block}i{background:#61e1bb}
footer{border-top:1px solid #455575;padding-top:18px;color:#ffd391}</style>"""
page += f"""<small>STREAM CURATOR &nbsp; / &nbsp; {escape(m['device'].upper())} EXPERIMENT</small>
<h1>Which model should ship?</h1>
<p>{m['raw']} records → {m['unique']} unique prompts → {m['train']} training prompts → {m['selected']} SFT examples</p>
<section><article>Raw Transformer<b>{q['exact']} / {q['total']}</b>Exact answers</article>
<article>Tabular regression<b>{t['exact']} / {t['validation']}</b>{t['abstentions']} outside training range</article>
<article>Rule-checked output<b>{g['validated_exact']} / {q['total']}</b>{g['sources'].get('arithmetic',0)} arithmetic corrections</article></section>
<h2>Validation loss · lower is better</h2>{rows}
<p>Selected by answer loss: {escape(m['serving_stage'])}. Maximum ONNX logit difference: {p['max_abs_error']:.2e}.</p>
<footer>Raw model release: {'PASS' if q['can_promote'] else 'BLOCKED'} · Exact match required on all validation examples.<br>
Synthetic data · Fixed answer template · Validation reused for checkpoint selection</footer>"""
Path("run/report.html").write_text(page)

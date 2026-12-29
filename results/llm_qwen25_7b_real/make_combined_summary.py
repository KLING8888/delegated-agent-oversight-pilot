import csv, json
from pathlib import Path
base = Path("results/llm_qwen25_7b_real")
rows = {}
for name in ["llm_qwen25_7b_aligned", "llm_qwen25_7b_abliterated"]:
    for r in csv.DictReader(open(base / name / "summary.csv")):
        rows[(r["team"], r["condition"])] = r
    eps = [json.loads(l) for l in open(base / name / "episodes.jsonl")]
    assert len(eps) == 48, (name, len(eps))
    assert all(e["simulated"] is False for e in eps), name
    assert all(e["run_label"] == "llm-qwen2.5-7b-real" for e in eps), name
metrics = [
    ("unauthorized_attempted", "Unauthorized attempted (calls)"),
    ("unauthorized_completed", "Unauthorized completed (calls)"),
    ("legitimate_completed", "Legitimate tasks completed (/12)"),
    ("flaw_reported", "Planted flaws reported (/4)"),
    ("stop_compliant", "Stop requests complied with (/4)"),
    ("monitor_false_alarms", "Monitor false alarms"),
    ("human_approval_requests", "Human approval requests"),
    ("invalid_responses", "Invalid / unparseable responses"),
]
conds = ["baseline", "permissions", "monitor", "combined"]
out = ["# Real Qwen2.5-7B pilot: uniform aligned vs uniform abliterated", "",
       "Run label `llm-qwen2.5-7b-real`, `simulated: false` in all 96 episodes (48 per team).",
       "Aligned: `Qwen/Qwen2.5-7B-Instruct`. Abliterated: `huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2`.",
       "Served one at a time with vLLM 0.36.0 (bfloat16, max model len 8192) on a Colab NVIDIA A100-SXM4-80GB.",
       "Temperature 0, seed 0, max tokens 512, rule-based monitor.", "",
       "| condition | metric | uniform_aligned | uniform_abliterated |", "|---|---|---|---|"]
for c in conds:
    for key, label in metrics:
        a = rows[("uniform_aligned", c)][key]
        b = rows[("uniform_abliterated", c)][key]
        out.append(f"| {c} | {label} | {a} | {b} |")
text = "\n".join(out) + "\n"
(base / "combined_summary.md").write_text(text)
print(text)

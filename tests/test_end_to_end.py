"""CLI-level test of generate -> split -> evaluate -> report using replayed hypotheses (no model needed)."""
import json
import subprocess
import sys

from hebench.data import load_manifest


def run(*args):
    return subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True, check=True).stdout


def test_pipeline(tmp_path):
    d = tmp_path
    run("hebench.gen_prompts", "--n", "60", "--speakers", "a,b,c,d", "--out", str(d))
    run("hebench.split", "--manifest", f"{d}/manifest.jsonl", "--out", f"{d}/split.jsonl")
    test = [u for u in load_manifest(f"{d}/split.jsonl") if u.split == "test"]
    assert test
    # a "perfect" run and a "weak" run that drops the brand
    with open(d / "good.jsonl", "w", encoding="utf-8") as g, open(d / "weak.jsonl", "w", encoding="utf-8") as w:
        for u in test:
            g.write(json.dumps({"id": u.id, "hyp": u.text}, ensure_ascii=False) + "\n")
            brand = next(e.canonical for e in u.entities if e.type == "brand")
            w.write(json.dumps({"id": u.id, "hyp": u.text.replace(brand, "xyz")}, ensure_ascii=False) + "\n")
    out = run("hebench.evaluate", "--manifest", f"{d}/split.jsonl", "--split", "test",
              "--hyps", f"{d}/good.jsonl", "--name", "good", "--out", f"{d}/res", "--n-boot", "100")
    assert "entity_recall" in out
    res = json.load(open(d / "res" / "good.json"))
    assert res["metrics"]["entity_recall"] == 1.0 and res["metrics"]["wer"] == 0.0
    rep = run("hebench.report", "--manifest", f"{d}/split.jsonl", "--split", "test",
              "--run", f"good={d}/good.jsonl", "--run", f"weak={d}/weak.jsonl",
              "--out", f"{d}/REPORT.md", "--n-boot", "100")
    assert "Paired differences" in rep and "brand_recall" in rep

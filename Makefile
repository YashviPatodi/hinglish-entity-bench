.PHONY: test smoke prompts split baseline dev lora report
test:
	python -m pytest -q
smoke:
	python scripts/smoke_pipeline.py --model openai/whisper-tiny
prompts:
	python -m hebench.gen_prompts --n 150 --speakers s1,s2,s3,s4 --out data
split:
	python -m hebench.split --manifest data/manifest.jsonl --out data/manifest.split.jsonl --by speaker
baseline:
	python -m hebench.evaluate --manifest data/manifest.split.jsonl --audio-root data --split test --model openai/whisper-small --language en --name base-small-en --out results
	python -m hebench.evaluate --manifest data/manifest.split.jsonl --audio-root data --split test --model openai/whisper-small --language hi --name base-small-hi --out results
dev:
	python -m hebench.evaluate --manifest data/manifest.split.jsonl --audio-root data --split dev --model openai/whisper-small --language en --name dev-base-small-en --out results
	python -m hebench.evaluate --manifest data/manifest.split.jsonl --audio-root data --split dev --model openai/whisper-small --language hi --name dev-base-small-hi --out results
lora:
	python -m hebench.finetune --manifest data/manifest.split.jsonl --audio-root data --base openai/whisper-small --language en --out runs/lora-small-en
	python -m hebench.evaluate --manifest data/manifest.split.jsonl --audio-root data --split test --model openai/whisper-small --adapter runs/lora-small-en --language en --name lora-small-en --out results
report:
	python -m hebench.report --manifest data/manifest.split.jsonl --split test --run base-en=results/base-small-en.hyps.jsonl --run base-hi=results/base-small-hi.hyps.jsonl --run lora-en=results/lora-small-en.hyps.jsonl --out results/REPORT.md

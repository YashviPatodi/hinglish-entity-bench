"""Compare several runs on the same split. The first run is the reference for paired differences.

  python -m hebench.report --manifest data/manifest.jsonl --split test \
      --run base=results/base.hyps.jsonl --run lora=results/lora.hyps.jsonl --out results/REPORT.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .data import apply_lexicon, load_lexicon, load_manifest
from .metrics import CLUSTERS, aggregate, bootstrap_ci, paired_bootstrap_diff, score_utterance
from .asr import ReplayTranscriber

KEYS = ["wer", "entity_recall", "brand_recall", "product_recall", "price_recall", "qty_recall",
        "utterance_all_entities_ok", "latin_word_recall", "runaway_rate"]
LOWER_IS_BETTER = {"wer", "runaway_rate"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--run", action="append", required=True, help="name=hyps.jsonl")
    ap.add_argument("--out", default="results/REPORT.md")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--lexicon", default="data/lexicon.json")
    ap.add_argument("--cluster", default="none", choices=CLUSTERS,
                    help="bootstrap unit: utterances (none) or whole speakers / templates")
    args = ap.parse_args()

    items = [u for u in load_manifest(args.manifest) if u.split == args.split]
    lexicon, lexicon_sha = load_lexicon(args.lexicon)
    if lexicon:
        apply_lexicon(items, lexicon)
    runs = {}
    for spec in args.run:
        name, path = spec.split("=", 1)
        hyps = ReplayTranscriber(path, [u.id for u in items]).transcribe([])
        runs[name] = [score_utterance(u, h) for u, h in zip(items, hyps)]

    names = list(runs)
    cis = {name: bootstrap_ci(runs[name], args.n_boot, cluster=args.cluster) for name in names}
    # drop columns that are n/a for every run (e.g. entity metrics on an external WER-only set)
    keys = [k for k in KEYS if any(k in cis[n] for n in names)]
    n_clusters = len({getattr(s, args.cluster) for s in runs[names[0]]}) if args.cluster != "none" else len(items)
    unit = "utterances" if args.cluster == "none" else f"{args.cluster}s ({n_clusters} clusters)"
    lines = [f"# Results on `{args.split}` split (n={len(items)} utterances)", "",
             f"Bootstrap resamples {unit}.",
             "Values with 95% bootstrap CI. Small n means wide intervals. "
             "WER and runaway_rate (hypothesis > 2x reference length, usually repetition loops): lower is better; all other metrics: higher is better. latin_word_recall: share of the Roman-script (English) words of a mixed-script reference found in the hypothesis.",
             f"Lexicon: `{args.lexicon}` sha256 {lexicon_sha[:12]}" if lexicon else "Lexicon: manifest aliases only", "",
             "| run | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for name in names:
        agg, ci = aggregate(runs[name]), cis[name]
        cells = [f"{agg[k]:.3f} [{ci[k][0]:.3f}, {ci[k][1]:.3f}]" if k in ci else "n/a" for k in keys]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    if len(names) > 1:
        lines += ["", f"## Paired differences vs `{names[0]}`", "",
                  "| run | metric | diff | 95% CI | P(diff>0) | diff>0 means |", "|---|---|---|---|---|---|"]
        for name in names[1:]:
            d = paired_bootstrap_diff(runs[names[0]], runs[name], args.n_boot, cluster=args.cluster)
            for k in keys:
                if k in d:
                    x = d[k]
                    sense = "worse" if k in LOWER_IS_BETTER else "better"
                    lines.append(f"| {name} | {k} | {x['diff']:+.3f} | [{x['lo']:+.3f}, {x['hi']:+.3f}] "
                                 f"| {x['p_positive']:.2f} | {sense} |")
        lines += ["", "Interpretation rule: treat a change as real only if its CI excludes 0."]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

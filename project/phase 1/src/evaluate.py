"""
evaluate.py -- Local Phase-1 evaluation.

Primary metric: BERTScore F1.  Secondary: ROUGE-L F1, BLEU-4.

Because the official references are private, you build your own held-out split:
hold out a portion of the training corpus, generate continuations for 512-word
prompts drawn from it, and keep the following 128 words as references.

Usage:
    python -m src.evaluate --prediction prediction.json --references refs.json

refs.json has the same shape as prediction.json: {"id": {"text": "..."}}.

Dependencies:
    pip install bert-score rouge-score sacrebleu
"""

from __future__ import annotations

import argparse
import json


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prediction", required=True)
    ap.add_argument("--references", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--bertscore-model", default="roberta-large",
                    help="encoder used for BERTScore (any encoder works locally)")
    args = ap.parse_args()

    preds = load_json(args.prediction)
    refs = load_json(args.references)
    ids = [k for k in preds if k in refs]
    if not ids:
        raise SystemExit("no overlapping ids between prediction and references")

    cands = [preds[k]["text"] for k in ids]
    refs_list = [refs[k]["text"] for k in ids]

    results = {}

    try:
        from bert_score import score as bs_score
        P, R, F1 = bs_score(cands, refs_list, lang=args.lang, model_type=args.bertscore_model,
                            verbose=False, idf=False)
        results["bertscore_f1"] = float(F1.mean())
        results["bertscore_precision"] = float(P.mean())
        results["bertscore_recall"] = float(R.mean())
    except Exception as e:  # pragma: no cover
        results["bertscore_f1"] = None
        results["bertscore_error"] = str(e)

    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL", "rouge1"], use_stemmer=True)
        rl = []
        for c, r in zip(cands, refs_list):
            rl.append(scorer.score(r, c)["rougeL"].fmeasure)
        results["rougeL_f1"] = sum(rl) / len(rl)
    except Exception as e:
        results["rougeL_f1"] = None
        results["rouge_error"] = str(e)

    try:
        from sacrebleu.metrics import BLEU
        bleu = BLEU(max_ngram_order=4, effective_order=True)
        results["bleu4"] = bleu.corpus_score(cands, [refs_list]).score
    except Exception as e:
        results["bleu4"] = None
        results["bleu_error"] = str(e)

    results["n"] = len(ids)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

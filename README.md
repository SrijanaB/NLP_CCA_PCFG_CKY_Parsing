# Project 5 - PCFG induction + CKY parsing (from scratch)

    pip install nltk
    python pcfg_cky.py                 # full experiment, ~30 s  -> results/
    python pcfg_cky.py --toy           # hand-checkable PP-ambiguity demo + printed CKY chart
    python pcfg_cky.py --demo "The company said it will sell the unit ."
    python pcfg_cky.py --max-len 30 --n-test 400   # longer sentences, ~2 min

| Brief requirement | Where |
|---|---|
| Induce PCFG (MLE) from treebank | `PCFG.induce`; rule probs verified to sum to 1 |
| CNF production rules | own `to_cnf` / `from_cnf`; `results/grammar_cnf.txt`, `grammar_*.tsv`, `cnf_examples.txt` |
| CKY, max-probability, backpointers | `cky()` (no NLTK parser; NLTK only supplies corpus + Tree class) |
| evalb P / R / F, crossing brackets | `Evalb` (own); `results/results.json`; official EVALB files in `results/evalb/` |
| PP attachment via evalb | `evalb_per_label["PP"]` (PP bracket P/R/F1) + `pp_attachment` (NP vs VP, confusion, error examples) |

Official EVALB output for the same predictions: `results/official_evalb_output.txt`
and `results_len30/official_evalb_output.txt`.

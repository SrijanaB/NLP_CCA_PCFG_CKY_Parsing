# PCFG Induction and CKY Parsing from Scratch

## Overview

This project implements a statistical constituency parser using Probabilistic Context-Free Grammar (PCFG) induction and the Viterbi CKY parsing algorithm.

The system is developed from scratch using Python and the Penn Treebank dataset. It covers grammar induction, Chomsky Normal Form conversion, probabilistic parsing and performance evaluation, with a focus on resolving syntactic ambiguity, particularly PP attachment.

# PCFG Induction and CKY Parsing from Scratch

A statistical constituency parser built from first principles using **Probabilistic Context-Free Grammar (PCFG)** induction and the **Viterbi CKY parsing algorithm**.

This project implements an end-to-end NLP parsing pipeline, covering treebank preprocessing, grammar induction, Chomsky Normal Form (CNF) transformation, probabilistic parsing and evaluation without relying on any pre-built parsing libraries.


## 🛠️ Technologies Used

| Component              | Technology                   |
| ---------------------- | ---------------------------- |
| Programming Language   | Python                       |
| NLP Dataset            | Penn Treebank                |
| Dataset Access         | NLTK                         |
| Parsing Algorithm      | Viterbi CKY                  |
| Grammar Model          | PCFG                         |
| Grammar Transformation | Chomsky Normal Form          |
| Evaluation             | Custom EVALB-style evaluator |
| Validation             | Official EVALB               |

## ⚙️ System Architecture

The project follows a layered pipeline consisting of the following modules:

1. **Corpus Loading and Preprocessing:** Loads the Penn Treebank, removes empty elements and normalizes grammatical labels.
2. **Unknown Word Handling:** Maps rare and unseen words to morphological signature classes.
3. **CNF Transformation:** Applies parent annotation, unary collapsing and Markovised right binarisation.
4. **PCFG Induction:** Estimates production-rule probabilities using Maximum Likelihood Estimation.
5. **CKY Parsing:** Uses Viterbi dynamic programming and backpointers to identify the most probable parse tree.
6. **Evaluation:** Computes parsing metrics and performs PP attachment analysis.
7. **Output Generation:** Exports grammar rules, predictions, evaluation results and EVALB-compatible files.



## 📈 Results

### Parsing Performance

| Evaluation Metric  | Up to 20 Words | Up to 30 Words |
| ------------------ | -------------: | -------------: |
| Labeled Precision  |         78.43% |         74.27% |
| Labeled Recall     |         78.25% |         74.89% |
| Labeled F1-Score   |     **78.34%** |     **74.58%** |
| Unlabeled F1-Score |         82.18% |         78.25% |
| Tagging Accuracy   |         91.17% |         91.76% |
| Coverage           |           100% |           100% |

### Induced Grammar Statistics

- Non-terminals: 3,006
- Binary Production Rules: 9,760
- Lexical Production Rules: 9,384
- Vocabulary Size: 5,402
- Valid Start Symbols: 11
- CNF Transformation Round-trip Accuracy: 100%

### PP Attachment Analysis

The parser achieved **81.51% accuracy** on genuinely ambiguous noun-versus-verb attachment cases (97 out of 119), provided the correct PP span was identified.


## 📁 Generated Outputs

Running the experiment generates a `results/` directory containing:

| File                        | Description                                       |
| --------------------------- | ------------------------------------------------- |
| `results.json`              | Overall evaluation metrics and experiment results |
| `predictions.jsonl`         | Per-sentence parsing predictions                  |
| `grammar_cnf.txt`           | Human-readable induced CNF grammar                |
| `grammar_binary_rules.tsv`  | Binary production rules                           |
| `grammar_lexical_rules.tsv` | Lexical production rules                          |
| `gold.mrg`                  | Gold-standard parse trees                         |
| `pred.mrg`                  | Predicted parse trees                             |
| CNF examples                | Worked grammar transformation examples            |



## Installation and Execution

Install the dependency:

```bash
pip install nltk
```

Run the complete experiment:

```bash
python pcfg_cky.py
```

Run the toy demonstration:

```bash
python pcfg_cky.py --toy
```

Parse a custom sentence:

```bash
python pcfg_cky.py --demo "The company said it will sell the unit"
```

## Contributors

- Srijana Bijjur
- Hasti Mitulbhai Bhalodia
- Balaram Pai H
  

**Institution:** BMS Institute of Technology & Management  
**Department:** Computer Science and Business Systems  
**Project Guide:** Mr. Uday Prasad  
**Academic Year:** 2025–2026

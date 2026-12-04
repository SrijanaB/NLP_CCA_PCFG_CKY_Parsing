#!/usr/bin/env python3
"""
Project 5 - PCFG induction and CKY parsing, built from scratch.

Pipeline
--------
1. Load the Penn Treebank sample (NLTK) and clean it (drop traces, function tags).
2. Split into train / test.
3. Convert training trees to Chomsky Normal Form (own code: unary collapse + right binarisation,
   with exact inverse; verified on all 3,914 trees).
4. Induce a PCFG by maximum likelihood:  P(A -> beta) = count(A -> beta) / count(A).
5. Parse test sentences with our OWN Viterbi-CKY (dynamic-programming chart + backpointers).
   No NLTK parser is used. NLTK only supplies the corpus and the Tree data structure.
6. Undo CNF and score against gold trees with an evalb-style metric (own implementation:
   labeled P/R/F1, crossing brackets, complete match, per-label scores incl. PP).
   gold.mrg / pred.mrg are also written so the OFFICIAL EVALB C program can be run:
       evalb -p COLLINS.prm results/evalb/gold.mrg results/evalb/pred.mrg
   (cross-check on my run: own F1 78.3 vs official 78.6; official evalb rejects sentences
   where a punctuation mark is mis-tagged, mine keeps them by using the gold punctuation mask.)
7. Prepositional-phrase (PP) attachment error analysis.

Usage
-----
    pip install nltk
    python pcfg_cky.py                      # full experiment
    python pcfg_cky.py --toy                # tiny hand-made grammar, shows PP ambiguity
    python pcfg_cky.py --demo "The company said it will sell the unit ."   (needs training first)
    python pcfg_cky.py --max-len 30 --n-test 400     # longer sentences (~2-3 min)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import nltk
from nltk import Tree

# --------------------------------------------------------------------------- #
# 1. Corpus loading and cleaning
# --------------------------------------------------------------------------- #
PUNCT = {",", ".", ":", "``", "''"}          # labels evalb ignores


def clean_label(label: str) -> str:
    """NP-SBJ-1 -> NP ; keep -LRB- / -RRB- as they are."""
    if label.startswith("-"):
        return label
    if "|" in label:                      # the one PTB oddity: ADVP|PRT -> PRT
        label = label.split("|")[-1]
    return label.split("-")[0].split("=")[0]


def clean_tree(t):
    """Remove -NONE- traces, empty nodes and function tags."""
    if isinstance(t, str):
        return t
    if t.label() == "-NONE-":
        return None
    kids = [clean_tree(c) for c in t]
    kids = [k for k in kids if k is not None]
    if not kids:
        return None
    return Tree(clean_label(t.label()), kids)


def load_treebank() -> List[Tree]:
    try:
        from nltk.corpus import treebank
        treebank.parsed_sents()[0]
    except LookupError:
        nltk.download("treebank", quiet=True)
        from nltk.corpus import treebank
    trees = []
    for t in treebank.parsed_sents():
        c = clean_tree(t)
        if c is not None and len(c.leaves()) > 0:
            trees.append(c)
    return trees


# --------------------------------------------------------------------------- #
# 2. Unknown-word handling
# --------------------------------------------------------------------------- #
def signature(w: str) -> str:
    """Map a rare / unseen word to a coarse class (digits, capitals, suffixes)."""
    if any(ch.isdigit() for ch in w):
        return "<UNK-NUM>"
    if w[0].isupper():
        return "<UNK-CAP>"
    if "-" in w:
        return "<UNK-HYPH>"
    for suf, name in (("ing", "ING"), ("ed", "ED"), ("ly", "LY"), ("ion", "ION"),
                      ("al", "AL"), ("s", "S")):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            return f"<UNK-{name}>"
    return "<UNK>"


# --------------------------------------------------------------------------- #
# 3. Chomsky Normal Form - written from scratch (no NLTK tree transforms)
#
#   (a) optional parent annotation   NP -> NP^S           (vertical Markovisation)
#   (b) unary collapse               (NP (NN dog)) -> (NP+NN dog)   so A -> B disappears
#   (c) right binarisation           A -> c1 c2 c3 c4  =>  A -> c1 A|<c1>
#                                                          A|<c1> -> c2 A|<c1-c2> ...
#                                    (horizontal Markov order = how many sibling labels
#                                     are remembered in the new intermediate label)
#   from_cnf() undoes (c), then (b), then (a) exactly.
# --------------------------------------------------------------------------- #
def _annotate(t, parent):
    if isinstance(t, str):
        return t
    label = t.label() if (parent is None or _is_preterminal(t)) else f"{t.label()}^{parent}"
    return Tree(label, [_annotate(c, t.label()) for c in t])


def _collapse(t):
    if isinstance(t, str):
        return t
    label, kids = t.label(), list(t)
    while len(kids) == 1 and isinstance(kids[0], Tree):
        label = f"{label}+{kids[0].label()}"
        kids = list(kids[0])
    return Tree(label, [_collapse(k) for k in kids])


def _binarize(t, horz):
    if isinstance(t, str):
        return t
    kids = [_binarize(k, horz) for k in t]
    base = t.label()

    def factor(rest, hist):
        if len(rest) <= 2:
            return rest
        first = rest[0]
        hist = (hist + [first.label()])[-horz:] if horz > 0 else []
        mid = Tree(f"{base}|<{'-'.join(hist)}>", factor(rest[1:], hist))
        return [first, mid]

    return Tree(base, factor(kids, []))


def _unbinarize(t):
    if isinstance(t, str):
        return t
    kids = []
    for c in t:
        c2 = _unbinarize(c)
        if isinstance(c2, Tree) and "|" in c2.label():
            kids.extend(list(c2))                      # splice intermediate node into parent
        else:
            kids.append(c2)
    return Tree(t.label(), kids)


def _uncollapse(t):
    if isinstance(t, str):
        return t
    kids = [_uncollapse(c) for c in t]
    parts = [p.split("^")[0] for p in t.label().split("+")]
    node = Tree(parts[-1], kids)
    for p in reversed(parts[:-1]):
        node = Tree(p, [node])
    return node


def to_cnf(t: Tree, horz: int, vert: int) -> Tree:
    if vert:
        t = _annotate(t, None)
    return _binarize(_collapse(t), horz)


def from_cnf(t: Tree) -> Tree:
    return _uncollapse(_unbinarize(t))


def is_cnf(t) -> bool:
    """Every node is either  A -> w  or  A -> B C."""
    kids = list(t)
    if len(kids) == 1 and isinstance(kids[0], str):
        return True
    return len(kids) == 2 and all(isinstance(k, Tree) and is_cnf(k) for k in kids)


# --------------------------------------------------------------------------- #
# 4. PCFG induction (maximum likelihood estimation)
# --------------------------------------------------------------------------- #
class PCFG:
    def __init__(self):
        self.bin: Dict[Tuple[str, str, str], float] = {}   # (A,B,C) -> log P
        self.lex: Dict[Tuple[str, str], float] = {}        # (A,word) -> log P
        self.roots: set = set()
        self.lexicon: set = set()
        self.bin_by_left: Dict[str, list] = {}
        self.lex_by_word: Dict[str, list] = {}

    # ---- construction ----------------------------------------------------
    @classmethod
    def induce(cls, cnf_trees: List[Tree]) -> "PCFG":
        bin_c, lex_c, lhs_c = Counter(), Counter(), Counter()
        roots = set()

        def walk(t: Tree):
            kids = list(t)
            A = t.label()
            if len(kids) == 1 and isinstance(kids[0], str):
                lex_c[(A, kids[0])] += 1
            elif len(kids) == 2 and all(isinstance(k, Tree) for k in kids):
                bin_c[(A, kids[0].label(), kids[1].label())] += 1
                walk(kids[0])
                walk(kids[1])
            else:
                raise ValueError(f"tree is not in CNF at node {A}: {kids}")
            lhs_c[A] += 1

        for t in cnf_trees:
            roots.add(t.label())
            walk(t)

        g = cls()
        for (A, B, C), c in bin_c.items():
            g.bin[(A, B, C)] = math.log(c / lhs_c[A])
        for (A, w), c in lex_c.items():
            g.lex[(A, w)] = math.log(c / lhs_c[A])
        g.roots = roots
        g.lexicon = {w for (_, w) in lex_c}
        g.index()
        return g

    def index(self):
        """Index rules so CKY can look them up fast."""
        self.bin_by_left = defaultdict(list)
        for (A, B, C), lp in self.bin.items():
            self.bin_by_left[B].append((C, A, lp))
        self.lex_by_word = defaultdict(list)
        for (A, w), lp in self.lex.items():
            self.lex_by_word[w].append((A, lp))

    def check_probabilities(self) -> float:
        """For every LHS the rule probabilities must sum to 1. Returns max error."""
        tot = defaultdict(float)
        for (A, _, _), lp in self.bin.items():
            tot[A] += math.exp(lp)
        for (A, _), lp in self.lex.items():
            tot[A] += math.exp(lp)
        return max(abs(v - 1.0) for v in tot.values())

    def stats(self) -> dict:
        nts = {A for (A, _, _) in self.bin} | {A for (A, _) in self.lex}
        return {"nonterminals": len(nts), "binary_rules": len(self.bin),
                "lexical_rules": len(self.lex), "vocabulary": len(self.lexicon),
                "start_symbols": sorted(self.roots)}


# --------------------------------------------------------------------------- #
# 5. Viterbi CKY (from scratch)
# --------------------------------------------------------------------------- #
def cky(words: List[str], g: PCFG, beam: int = 0, backoff: float = 0.0):
    """
    chart[i][j][A] = (best log-prob of A spanning words[i:j], backpointer)
    backpointer = None for lexical rules, or (k, B, C) for binary rules.
    Returns (tree in CNF or None, log-prob, chart).
    """
    n = len(words)
    toks = []
    for w in words:
        if w in g.lexicon:
            toks.append(w)
        else:
            s = signature(w)
            toks.append(s if s in g.lex_by_word else "<UNK>")

    chart = [[{} for _ in range(n + 1)] for _ in range(n + 1)]
    for i, w in enumerate(toks):                       # width-1 spans (lexical rules)
        cell = chart[i][i + 1]
        for A, lp in g.lex_by_word.get(w, ()):
            cell[A] = (lp, None)
        if backoff:                                    # smoothing: known word, unseen tag
            s = signature(words[i])
            s = s if s in g.lex_by_word else "<UNK>"
            for A, lp in g.lex_by_word.get(s, ()):
                if A not in cell:
                    cell[A] = (lp - backoff, None)

    for width in range(2, n + 1):                      # wider spans, bottom-up
        for i in range(0, n - width + 1):
            j = i + width
            cell: Dict[str, tuple] = {}
            for k in range(i + 1, j):                  # every split point
                left, right = chart[i][k], chart[k][j]
                if not left or not right:
                    continue
                for B, (lpB, _) in left.items():
                    for C, A, lpr in g.bin_by_left.get(B, ()):
                        r = right.get(C)
                        if r is None:
                            continue
                        lp = lpr + lpB + r[0]
                        cur = cell.get(A)
                        if cur is None or lp > cur[0]:
                            cell[A] = (lp, (k, B, C))
            if beam and len(cell) > beam:              # optional pruning (approximate)
                cell = dict(sorted(cell.items(), key=lambda kv: -kv[1][0])[:beam])
            chart[i][j] = cell

    top = chart[0][n]
    best, best_lp = None, -math.inf
    for A in g.roots:
        if A in top and top[A][0] > best_lp:
            best, best_lp = A, top[A][0]
    if best is None:
        return None, -math.inf, chart

    def build(i, j, A):
        _, back = chart[i][j][A]
        if back is None:
            return Tree(A, [words[i]])
        k, B, C = back
        return Tree(A, [build(i, k, B), build(k, j, C)])

    return build(0, n, best), best_lp, chart


def flat_fallback(words: List[str], g: PCFG) -> Tree:
    """If no parse exists: flat S over most-likely tags (counted as a parse failure)."""
    kids = []
    for w in words:
        t = w if w in g.lexicon else (signature(w) if signature(w) in g.lex_by_word else "<UNK>")
        cands = g.lex_by_word.get(t, [("NN", 0.0)])
        tag = max(cands, key=lambda x: x[1])[0].split("+")[-1]
        kids.append(Tree(tag, [w]))
    return Tree("S", kids)


def print_chart(chart, words, top=3):
    """Human-readable chart (for the step-by-step walkthrough in the report)."""
    n = len(words)
    for width in range(1, n + 1):
        for i in range(0, n - width + 1):
            j = i + width
            cell = chart[i][j]
            items = sorted(cell.items(), key=lambda kv: -kv[1][0])[:top]
            txt = ", ".join(f"{A}:{math.exp(lp):.3g}" for A, (lp, _) in items)
            print(f"  [{i},{j}] {' '.join(words[i:j])!r:40s} {txt}")


# --------------------------------------------------------------------------- #
# 6. evalb-style evaluation
# --------------------------------------------------------------------------- #
def _is_preterminal(t) -> bool:
    return isinstance(t, Tree) and len(t) == 1 and isinstance(t[0], str)


def punct_mask(gold: Tree) -> List[bool]:
    """True for every word the GOLD tree tags as punctuation (evalb ignores these words)."""
    return [lab in PUNCT for (_, lab) in gold.pos()]


def brackets(tree: Tree, skip: Optional[List[bool]] = None) -> List[Tuple[str, int, int]]:
    """Labeled constituents (label, start, end) over non-punctuation words, POS tags excluded.
    `skip` is the gold punctuation mask, applied to gold AND prediction so spans stay aligned
    even if the parser mis-tags a punctuation mark."""
    if skip is None:
        skip = punct_mask(tree)
    out, pos, idx = [], [0], [0]

    def rec(t):
        if _is_preterminal(t):
            if not skip[idx[0]]:
                pos[0] += 1
            idx[0] += 1
            return
        s = pos[0]
        for c in t:
            rec(c)
        if pos[0] > s:
            out.append((t.label(), s, pos[0]))

    rec(tree)
    return out


def pos_tags(tree: Tree, skip: List[bool]) -> List[str]:
    return [lab for i, (_, lab) in enumerate(tree.pos()) if not skip[i]]


def crosses(a, b) -> bool:
    return a[0] < b[0] < a[1] < b[1] or b[0] < a[0] < b[1] < a[1]


class Evalb:
    def __init__(self):
        self.match = self.gold = self.pred = 0
        self.umatch = 0
        self.sents = self.complete = self.zero_cross = 0
        self.cross_total = 0
        self.tag_ok = self.tag_n = 0
        self.lab_gold, self.lab_pred, self.lab_match = Counter(), Counter(), Counter()

    def add(self, gold: Tree, pred: Tree):
        skip = punct_mask(gold)
        g, p = brackets(gold, skip), brackets(pred, skip)
        gc, pc = Counter(g), Counter(p)
        for (lab, _, _), c in gc.items():
            self.lab_gold[lab] += c
        for (lab, _, _), c in pc.items():
            self.lab_pred[lab] += c
        for (lab, _, _), c in (gc & pc).items():
            self.lab_match[lab] += c
        self.match += sum((gc & pc).values())
        self.umatch += sum((Counter((s, e) for _, s, e in g) & Counter((s, e) for _, s, e in p)).values())
        self.gold += len(g)
        self.pred += len(p)
        self.sents += 1
        self.complete += int(gc == pc)
        gspans = [(s, e) for _, s, e in g]
        cr = sum(1 for _, s, e in p if any(crosses((s, e), gs) for gs in gspans))
        self.cross_total += cr
        self.zero_cross += int(cr == 0)
        gt, pt = pos_tags(gold, skip), pos_tags(pred, skip)
        self.tag_n += len(gt)
        self.tag_ok += sum(a == b for a, b in zip(gt, pt))

    def per_label(self, min_gold: int = 20) -> dict:
        """evalb-style labeled P/R/F1 for each constituent type (PP, NP, VP, S, ...)."""
        out = {}
        for lab, ng in self.lab_gold.most_common():
            if ng < min_gold and lab != "PP":
                continue
            m, npred = self.lab_match[lab], self.lab_pred[lab]
            P = m / npred if npred else 0.0
            R = m / ng if ng else 0.0
            F = 2 * P * R / (P + R) if P + R else 0.0
            out[lab] = {"gold": ng, "pred": npred, "matched": m,
                        "precision": round(100 * P, 2), "recall": round(100 * R, 2), "f1": round(100 * F, 2)}
        return out

    def report(self) -> dict:
        P = self.match / self.pred if self.pred else 0.0
        R = self.match / self.gold if self.gold else 0.0
        F = 2 * P * R / (P + R) if P + R else 0.0
        uP = self.umatch / self.pred if self.pred else 0.0
        uR = self.umatch / self.gold if self.gold else 0.0
        uF = 2 * uP * uR / (uP + uR) if uP + uR else 0.0
        return {
            "sentences": self.sents,
            "labeled_precision": round(100 * P, 2),
            "labeled_recall": round(100 * R, 2),
            "labeled_f1": round(100 * F, 2),
            "unlabeled_precision": round(100 * uP, 2),
            "unlabeled_recall": round(100 * uR, 2),
            "unlabeled_f1": round(100 * uF, 2),
            "complete_match_pct": round(100 * self.complete / self.sents, 2) if self.sents else 0.0,
            "avg_crossing_brackets": round(self.cross_total / self.sents, 3) if self.sents else 0.0,
            "zero_crossing_pct": round(100 * self.zero_cross / self.sents, 2) if self.sents else 0.0,
            "tagging_accuracy": round(100 * self.tag_ok / self.tag_n, 2) if self.tag_n else 0.0,
        }


# --------------------------------------------------------------------------- #
# 7. PP-attachment analysis
# --------------------------------------------------------------------------- #
def _category(parent_label: str) -> str:
    if parent_label in ("NP", "NX", "NAC"):
        return "NP"
    if parent_label == "VP":
        return "VP"
    return "OTHER"


def pp_nodes(tree: Tree, skip: Optional[List[bool]] = None) -> Dict[Tuple[int, int], str]:
    """span of every PP -> category of its parent (NP / VP / OTHER)."""
    if skip is None:
        skip = punct_mask(tree)
    res, pos, idx = {}, [0], [0]

    def rec(t, parent):
        if _is_preterminal(t):
            if not skip[idx[0]]:
                pos[0] += 1
            idx[0] += 1
            return
        s = pos[0]
        for c in t:
            rec(c, t.label())
        if t.label() == "PP" and pos[0] > s and (s, pos[0]) not in res:
            res[(s, pos[0])] = _category(parent) if parent else "OTHER"

    rec(tree, None)
    return res


class PPAnalysis:
    def __init__(self):
        self.total = self.span_found = self.attach_correct = 0
        self.confusion = Counter()                 # (gold_cat, pred_cat)
        self.pred_pp_spurious = 0
        self.examples: List[dict] = []

    def add(self, words: List[str], gold: Tree, pred: Tree):
        skip = punct_mask(gold)
        gpp, ppp = pp_nodes(gold, skip), pp_nodes(pred, skip)
        nonpunct = [w for i, (w, _) in enumerate(gold.pos()) if not skip[i]]
        for span, gcat in gpp.items():
            self.total += 1
            if span not in ppp:
                self.confusion[(gcat, "SPAN-MISSED")] += 1
                continue
            self.span_found += 1
            pcat = ppp[span]
            self.confusion[(gcat, pcat)] += 1
            if pcat == gcat:
                self.attach_correct += 1
            elif len(self.examples) < 25 and gcat in ("NP", "VP") and pcat in ("NP", "VP"):
                self.examples.append({
                    "sentence": " ".join(words),
                    "pp": " ".join(nonpunct[span[0]:span[1]]),
                    "gold_attachment": gcat, "predicted_attachment": pcat})
        self.pred_pp_spurious += sum(1 for s in ppp if s not in gpp)

    def report(self) -> dict:
        amb_total = sum(v for (g, p), v in self.confusion.items() if g in ("NP", "VP") and p in ("NP", "VP"))
        amb_ok = sum(v for (g, p), v in self.confusion.items() if g == p and g in ("NP", "VP"))
        return {
            "gold_PPs": self.total,
            "PP_span_recall_pct": round(100 * self.span_found / self.total, 2) if self.total else 0.0,
            "attachment_category_accuracy_given_span_pct":
                round(100 * self.attach_correct / self.span_found, 2) if self.span_found else 0.0,
            "NP_vs_VP_attachment_accuracy_pct": round(100 * amb_ok / amb_total, 2) if amb_total else 0.0,
            "spurious_predicted_PPs": self.pred_pp_spurious,
            "confusion_gold_vs_pred": {f"{g}->{p}": v for (g, p), v in sorted(self.confusion.items())},
            "error_examples": self.examples,
        }


# --------------------------------------------------------------------------- #
# Exports: CNF grammar, CNF examples, files for the official evalb program
# --------------------------------------------------------------------------- #
def export_grammar(g: PCFG, out: str):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "grammar_cnf.txt"), "w", encoding="utf-8") as f:
        f.write("# PCFG in Chomsky Normal Form, induced by maximum likelihood\n")
        f.write(f"# start symbols: {', '.join(sorted(g.roots))}\n")
        f.write(f"# {len(g.bin)} binary rules, {len(g.lex)} lexical rules\n\n## BINARY RULES  A -> B C  [P]\n")
        for (A, B, C), lp in sorted(g.bin.items(), key=lambda kv: (kv[0][0], -kv[1])):
            f.write(f"{A} -> {B} {C}  [{math.exp(lp):.6f}]\n")
        f.write("\n## LEXICAL RULES  A -> 'word'  [P]\n")
        for (A, w), lp in sorted(g.lex.items(), key=lambda kv: (kv[0][0], -kv[1])):
            f.write(f"{A} -> '{w}'  [{math.exp(lp):.6f}]\n")
    with open(os.path.join(out, "grammar_binary_rules.tsv"), "w", encoding="utf-8") as f:
        f.write("lhs\trhs1\trhs2\tprobability\n")
        for (A, B, C), lp in sorted(g.bin.items()):
            f.write(f"{A}\t{B}\t{C}\t{math.exp(lp):.8f}\n")
    with open(os.path.join(out, "grammar_lexical_rules.tsv"), "w", encoding="utf-8") as f:
        f.write("lhs\tword\tprobability\n")
        for (A, w), lp in sorted(g.lex.items()):
            f.write(f"{A}\t{w}\t{math.exp(lp):.8f}\n")


def export_cnf_examples(trees: List[Tree], horz: int, vert: int, out: str, k: int = 5):
    os.makedirs(out, exist_ok=True)
    short = [t for t in trees if 6 <= len(t.leaves()) <= 12][:k]
    with open(os.path.join(out, "cnf_examples.txt"), "w", encoding="utf-8") as f:
        for i, t in enumerate(short, 1):
            c = to_cnf(t, horz, vert)
            f.write(f"===== Example {i}: {' '.join(t.leaves())}\n--- original tree\n{t.pformat()}\n")
            f.write(f"--- CNF tree (unary collapse + right binarisation, horz={horz}, vert={vert})\n{c.pformat()}\n")
            f.write("--- productions used\n")
            for sub in c.subtrees():
                kids = list(sub)
                rhs = f"'{kids[0]}'" if isinstance(kids[0], str) else " ".join(k.label() for k in kids)
                f.write(f"    {sub.label()} -> {rhs}\n")
            f.write(f"--- recovered after undoing CNF == original: {from_cnf(c) == t}\n\n")


def export_for_evalb(gold: List[Tree], pred: List[Tree], out: str):
    """One bracketed tree per line, wrapped in TOP, ready for the official EVALB program."""
    d = os.path.join(out, "evalb")
    os.makedirs(d, exist_ok=True)
    for name, ts in (("gold.mrg", gold), ("pred.mrg", pred)):
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            for t in ts:
                f.write("(TOP " + " ".join(str(t).split()) + ")\n")
    with open(os.path.join(d, "README.txt"), "w") as f:
        f.write("Official evalb:  evalb -p COLLINS.prm gold.mrg pred.mrg\n"
                "(EVALB is the C program by Satoshi Sekine & Michael Collins; use its bundled COLLINS.prm.)\n")


# --------------------------------------------------------------------------- #
# Experiment driver
# --------------------------------------------------------------------------- #
def train_grammar(train_trees: List[Tree], min_count: int, horz: int, vert: int):
    counts = Counter(w for t in train_trees for w in t.leaves())
    cnf_trees = []
    for t in train_trees:
        t = t.copy(deep=True)
        for p in t.treepositions("leaves"):
            w = t[p]
            if counts[w] < min_count:
                t[p] = signature(w)
        cnf_trees.append(to_cnf(t, horz, vert))
    return PCFG.induce(cnf_trees), cnf_trees


def roundtrip_check(trees: List[Tree], horz: int, vert: int) -> float:
    ok = sum(from_cnf(to_cnf(t, horz, vert)) == t for t in trees)
    return ok / len(trees)


def run_experiment(args):
    t0 = time.time()
    trees = load_treebank()
    cut = int(len(trees) * args.train_frac)
    train, test = trees[:cut], trees[cut:]
    test = [t for t in test if 2 <= len(t.leaves()) <= args.max_len][: args.n_test]
    print(f"Treebank sentences: {len(trees)} | train: {len(train)} | test (len<= {args.max_len}): {len(test)}")

    rt = roundtrip_check(trees, args.horz, args.vert)
    cnf_ok = sum(is_cnf(to_cnf(t, args.horz, args.vert)) for t in trees)
    print(f"CNF check on all {len(trees)} trees: strictly binary/lexical = {cnf_ok}/{len(trees)}, "
          f"CNF -> un-CNF == original: {100 * rt:.1f}%")

    g, _ = train_grammar(train, args.min_count, args.horz, args.vert)
    st = g.stats()
    print(f"Grammar: {st['nonterminals']} nonterminals, {st['binary_rules']} binary rules, "
          f"{st['lexical_rules']} lexical rules, vocab {st['vocabulary']}")
    print(f"MLE check - max |sum P(rules of A) - 1| = {g.check_probabilities():.2e}")

    ev, pp = Evalb(), PPAnalysis()
    failures, retried, preds_out = 0, 0, []
    gold_list, pred_list = [], []
    t1 = time.time()
    for idx, gold in enumerate(test, 1):
        words = gold.leaves()
        tree, lp, _ = cky(words, g, beam=args.beam)
        if tree is None and args.backoff:              # retry once with lexical back-off smoothing
            tree, lp, _ = cky(words, g, beam=args.beam, backoff=args.backoff)
            retried += 1
        if tree is None:
            failures += 1
            pred = flat_fallback(words, g)
        else:
            pred = from_cnf(tree)
        ev.add(gold, pred)
        pp.add(words, gold, pred)
        gold_list.append(gold)
        pred_list.append(pred)
        preds_out.append({"words": words, "log_prob": None if tree is None else lp,
                          "pred": " ".join(str(pred).split()), "gold": " ".join(str(gold).split())})
        if idx % 25 == 0 or idx == len(test):
            print(f"  parsed {idx}/{len(test)}  ({time.time() - t1:.0f}s)", flush=True)

    result = {
        "config": vars(args), "grammar": st,
        "parse_failures": failures, "parsed_after_backoff_retry": retried - failures, "coverage_pct": round(100 * (1 - failures / len(test)), 2),
        "evalb": ev.report(), "evalb_per_label": ev.per_label(), "pp_attachment": pp.report(),
        "parse_seconds": round(time.time() - t1, 1),
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    export_grammar(g, args.out)
    export_cnf_examples(train, args.horz, args.vert, args.out)
    export_for_evalb(gold_list, pred_list, args.out)
    with open(os.path.join(args.out, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for r in preds_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n================ RESULTS (evalb-style) ================")
    for k, v in result["evalb"].items():
        print(f"{k:28s} {v}")
    print(f"{'parse_failures':28s} {failures} (coverage {result['coverage_pct']}%)")
    print("\n========== evalb-style scores per constituent type ==========")
    print(f"{'label':8s}{'gold':>7s}{'pred':>7s}{'P':>8s}{'R':>8s}{'F1':>8s}")
    for lab, d in list(result["evalb_per_label"].items())[:10]:
        print(f"{lab:8s}{d['gold']:>7d}{d['pred']:>7d}{d['precision']:>8.2f}{d['recall']:>8.2f}{d['f1']:>8.2f}")
    print("\n============ PP-attachment analysis ===================")
    d = result["evalb_per_label"].get("PP")
    if d:
        print(f"{'PP brackets (evalb) P/R/F1':45s} {d['precision']} / {d['recall']} / {d['f1']}")
    r = result["pp_attachment"]
    for k in ("gold_PPs", "PP_span_recall_pct", "attachment_category_accuracy_given_span_pct",
              "NP_vs_VP_attachment_accuracy_pct", "spurious_predicted_PPs"):
        print(f"{k:45s} {r[k]}")
    print("confusion (gold->pred):", r["confusion_gold_vs_pred"])
    for e in r["error_examples"][:5]:
        print(f"  - PP '{e['pp']}': gold={e['gold_attachment']}, predicted={e['predicted_attachment']}")
    print(f"\nSaved to {args.out}/: results.json, predictions.jsonl, grammar_cnf.txt, grammar_*.tsv, "
          f"cnf_examples.txt, evalb/gold.mrg, evalb/pred.mrg  (total {time.time() - t0:.0f}s)")
    return g


# --------------------------------------------------------------------------- #
# Toy demo: the classic PP-attachment ambiguity, hand-checkable
# --------------------------------------------------------------------------- #
def toy_demo():
    g = PCFG()
    rules = {  # all in CNF; probabilities per LHS sum to 1
        ("S", "NP", "VP"): 1.0,
        ("VP", "V", "NP"): 0.7, ("VP", "VP", "PP"): 0.3,
        ("NP", "Det", "N"): 0.5, ("NP", "NP", "PP"): 0.2,
        ("PP", "P", "NP"): 1.0,
    }
    lex = {("NP", "I"): 0.3, ("V", "saw"): 1.0, ("Det", "the"): 1.0,
           ("N", "man"): 0.5, ("N", "telescope"): 0.5, ("P", "with"): 1.0}
    g.bin = {k: math.log(p) for k, p in rules.items()}
    g.lex = {k: math.log(p) for k, p in lex.items()}
    g.roots = {"S"}
    g.lexicon = {w for (_, w) in lex}
    g.index()

    words = "I saw the man with the telescope".split()
    tree, lp, chart = cky(words, g)
    print("Sentence:", " ".join(words))
    print("Best parse :", " ".join(str(tree).split()))
    print(f"P(best parse) = {math.exp(lp):.6f}\n")

    # hand-computed probabilities of the two competing analyses,
    # explicit products, written out so they can be checked by hand:
    subj = 0.3                                         # NP -> I
    v_saw = 1.0
    the_man = 0.5 * 1.0 * 0.5                          # NP->Det N, Det->the, N->man
    the_tel = 0.5 * 1.0 * 0.5
    pp = 1.0 * 1.0 * the_tel                           # PP -> P NP, P -> with
    verb_attach = 1.0 * subj * 0.3 * (0.7 * v_saw * the_man) * pp
    noun_attach = 1.0 * subj * 0.7 * v_saw * (0.2 * the_man * pp)
    print(f"verb attachment  (VP -> VP PP)  P = {verb_attach:.6f}")
    print(f"noun attachment  (NP -> NP PP)  P = {noun_attach:.6f}")
    assert abs(math.exp(lp) - max(verb_attach, noun_attach)) < 1e-12, "CKY disagrees with hand calculation!"
    print("OK: CKY picked the higher-probability parse, matching the hand calculation.\n")
    print("Chart (top entries per cell):")
    print_chart(chart, words)


def main():
    ap = argparse.ArgumentParser(description="PCFG induction + CKY parsing from scratch")
    ap.add_argument("--train-frac", type=float, default=0.9)
    ap.add_argument("--max-len", type=int, default=20, help="max test sentence length")
    ap.add_argument("--n-test", type=int, default=200, help="max number of test sentences")
    ap.add_argument("--min-count", type=int, default=2, help="words rarer than this -> UNK class")
    ap.add_argument("--horz", type=int, default=2, help="horizontal Markovisation")
    ap.add_argument("--vert", type=int, default=1, help="vertical Markovisation (1 = parent annotation)")
    ap.add_argument("--beam", type=int, default=0, help="prune each chart cell to top-K (0 = exact Viterbi)")
    ap.add_argument("--backoff", type=float, default=5.0,
                    help="if a sentence has no parse, retry with this log-penalty back-off (0 = off)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--toy", action="store_true", help="run the hand-checkable toy grammar and exit")
    ap.add_argument("--demo", type=str, default=None, help="parse this sentence after training")
    args = ap.parse_args()

    if args.toy:
        toy_demo()
        return

    if args.demo:
        trees = load_treebank()
        g, _ = train_grammar(trees[: int(len(trees) * args.train_frac)], args.min_count, args.horz, args.vert)
        words = args.demo.split()
        tree, lp, chart = cky(words, g, beam=args.beam)
        if tree is None and args.backoff:
            tree, lp, chart = cky(words, g, beam=args.beam, backoff=args.backoff)
        if tree is None:
            print("No parse found.")
        else:
            t = from_cnf(tree)
            print(f"log P = {lp:.3f}")
            t.pretty_print()
        return

    run_experiment(args)


if __name__ == "__main__":
    main()

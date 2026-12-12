"""
langid_scorer.py -- word-level English / Tagalog / Both / Other labelling
for Taglish text, using only three frozen resource files (no live spell
checker, no wordfreq at scoring time):

    english_wordlist.txt      tagalog_wordlist.txt      collision_table.tsv

(see build_wordlists.py for how they are built and why)

LABELS
------
    E  English only          T  Tagalog only
    B  Both: in both lists and genuinely ambiguous by relative frequency
    O  Other: in neither list (names, slang, typos, noise ...)

HOW A TOKEN IS LABELLED (in this order)
----------------------------------------
 1. Lookup. In English list only -> E.  In Tagalog list only -> T.
    In both -> the label from collision_table.tsv (T / E / B / O).
 2. Elongation: "hereeee" -> "here", "nooooo" -> "no" (runs of 3+ letters
    collapsed to 1 or 2) and looked up again.
 3. Tagalog morphology for tokens still unknown. Strips, in this order,
    prefix -> infix (-um-, -in-) -> reduplication -> suffix (-in/-an/-hin/
    -han) -> linker (-ng), and checks whether the root is a Tagalog word
    (e.g. naaalala -> alala, sisirain -> sira, niyayabang -> yabang,
    ipapanalo -> panalo, tawang -> tawa). Also tries the informal spelling
    e->i / o->u at the end of the word (mangyayare -> mangyayari).
 4. Tagalog-affixed ENGLISH roots (nag-escort, mageescort, binabash) are
    labelled T, the convention used by the annotator, ONLY when a strong
    verbal prefix (mag-/nag-/pag-/ipa-...) is present or an infix AND
    reduplication are both present. They are listed in `morph_tokens`.
 5. Otherwise O.

TEXT CLEANING (fixes found in the validation error analysis)
-------------------------------------------------------------
 - HTML entities are unescaped, so Reddit's "&gt;" quote marker no longer
   shows up as the "word" gt.
 - URLs, r/subreddit and u/user mentions, and tokens containing digits are
   removed.
 - Apostrophes inside words are dropped: "doesn't" -> "doesnt",
   "s'ya" -> "sya" (the English list contains the apostrophe-less forms).

OUTPUT COLUMNS ADDED
---------------------
    english_pct, tagalog_pct, both_pct, other_pct   per-comment shares
    n_tokens
    collision_pct   share of tokens that were in BOTH lists before the
                    collision table resolved them (how often the
                    dictionaries disagree about a token)
    word_labels     "word/L word/L ..." for annotation and spot checks
    morph_tokens    tokens labelled via morphology ("word:native|loan")

USAGE
-----
    python3 langid_scorer.py
    python3 langid_scorer.py --input my.csv --text-column body --output out.csv
"""

import argparse
import csv
import html
import re
import sys
from collections import Counter

import pandas as pd

VOWELS = set("aeiou")

STRONG_PREFIXES = ["nakapag", "makapag", "ipinag", "magpa", "nagpa", "pinag",
                   "ipag", "nang", "mang", "naka", "maka", "nag", "mag",
                   "pag", "ipa"]
WEAK_PREFIXES = ["pinaka", "napa", "mapa", "ika", "nai", "mai", "pang", "pam",
                 "pan", "ma", "na", "pa", "ka", "ni", "an", "i"]
ALL_PREFIXES = sorted(STRONG_PREFIXES + WEAK_PREFIXES, key=len, reverse=True)
STRONG_SET = set(STRONG_PREFIXES)
INFIXES = ["um", "in"]
SUFFIXES = ["han", "hin", "an", "in"]

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"(?<![A-Za-z0-9])/?[ru]/\w+")
DIGIT_TOKEN_RE = re.compile(r"\b\w*\d\w*\b")
TOKEN_RE = re.compile(r"[A-Za-zÑñ]+(?:['’][A-Za-zÑñ]+)*")
LAUGHTER_RE = re.compile(r"^[aeiou]?(?:[hj][aeiou]+h?){2,}$")   # haha, hehe, huhu, jajaja


def clean_text(text):
    t = html.unescape(str(text))
    t = URL_RE.sub(" ", t)
    t = MENTION_RE.sub(" ", t)
    t = DIGIT_TOKEN_RE.sub(" ", t)
    return t


def tokenize(text):
    out = []
    for tok in TOKEN_RE.findall(clean_text(text)):
        tok = tok.lower().replace("’", "'").replace("'", "")
        if tok:
            out.append(tok)
    return out


def elongation_variants(w):
    out = []
    for v in (re.sub(r"(.)\1{2,}", r"\1", w), re.sub(r"(.)\1{2,}", r"\1\1", w)):
        if v != w and v not in out:
            out.append(v)
    return out


def _redups(w):
    out = []
    if len(w) >= 5 and w[0] not in VOWELS and w[1] in VOWELS and w[:2] == w[2:4]:
        out.append(w[2:])                      # CV reduplication: sisira -> sira
    if len(w) >= 4 and w[0] in VOWELS and w[0] == w[1]:
        out.append(w[1:])                      # V reduplication: aalala -> alala
    return out


def _ortho_variants(w):
    vs = [w]
    if w.endswith("e"):
        vs.append(w[:-1] + "i")
    if w.endswith("o"):
        vs.append(w[:-1] + "u")
    return vs


class Classifier:
    def __init__(self, english, tagalog, collisions):
        self.E, self.T, self.C = english, tagalog, collisions
        self._morph_cache = {}

    # -- step 1 ------------------------------------------------------------
    def lookup(self, w):
        in_e, in_t = w in self.E, w in self.T
        if in_e and in_t:
            return self.C.get(w, "B"), True
        if in_e:
            return "E", False
        if in_t:
            return "T", False
        return None, False

    # -- steps 3-4 ---------------------------------------------------------
    def _candidates(self, w):
        """All (root, flags, stripped_prefix) reachable by the ordered moves."""
        results = set()

        def rec(cur, stage, flags, prefix):
            results.add((cur, flags, prefix))
            if stage <= 0:
                for p in ALL_PREFIXES:
                    if cur.startswith(p) and len(cur) - len(p) >= 3:
                        f = flags | {"strong" if p in STRONG_SET else "weak"}
                        rec(cur[len(p):], 1, f, p)
            if stage <= 1 and "infix" not in flags:
                nxt = 0 if stage == 0 else 2      # infix first -> prefix may still follow
                for inf in INFIXES:
                    if cur.startswith(inf) and len(cur) - len(inf) >= 3 \
                            and cur[len(inf)] in VOWELS:
                        rec(cur[len(inf):], nxt, flags | {"infix"}, prefix)
                    if len(cur) >= 5 and cur[0] not in VOWELS and cur[1:3] == inf:
                        rec(cur[0] + cur[3:], nxt, flags | {"infix"}, prefix)
            if stage <= 2:
                for r in _redups(cur):
                    rec(r, 3, flags | {"redup"}, prefix)
            if stage <= 3:
                for s in SUFFIXES:
                    if cur.endswith(s) and len(cur) - len(s) >= 3:
                        sf = "suffix_h" if s in ("han", "hin") else "suffix_v"
                        rec(cur[:-len(s)], 4, flags | {sf}, prefix)
            if stage <= 4 and cur.endswith("ng") and len(cur) >= 5:
                rec(cur[:-2], 5, flags | {"linker"}, prefix)
                rec(cur[:-1], 5, flags | {"linker"}, prefix)

        rec(w, 0, frozenset(), "")
        return [c for c in results if c[1]]          # drop the untouched word

    def morphology(self, w):
        if w in self._morph_cache:
            return self._morph_cache[w]
        result = None
        loan_hit = False
        for v in _ortho_variants(w):
            for root, flags, prefix in self._candidates(v):
                forms = [root]
                if prefix and "redup" in flags and "infix" not in flags:
                    forms.append(prefix + root)       # mangyayari -> mangyari
                for j, c in enumerate(forms):
                    if j == 0 and prefix == "i" and len(c) < 5:
                        continue
                    # bare -an/-in on a vowel-final root is not Tagalog
                    # (it would be -han/-hin) and is how "italian" -> "itali"
                    # sneaks in; require another morphological signal.
                    if ("suffix_v" in flags and c[-1] in VOWELS
                            and not (flags - {"suffix_v", "linker"})):
                        continue
                    if len(c) >= 3 and c in self.T:
                        result = "native"
                        break
                    if (len(c) >= 4 and c in self.E and c not in self.T
                            and ("strong" in flags
                                 or ("infix" in flags and "redup" in flags))):
                        loan_hit = True
                if result:
                    break
            if result:
                break
        if result is None and loan_hit:
            result = "loan"
        self._morph_cache[w] = result
        return result

    # -- public ------------------------------------------------------------
    def classify(self, w):
        """Return (label, note). note in '', 'collision', 'elong',
        'morph:native', 'morph:loan'."""
        if LAUGHTER_RE.match(w):
            return "O", "laughter"
        lab, coll = self.lookup(w)
        if lab:
            return lab, ("collision" if coll else "")
        for v in elongation_variants(w):
            lab, coll = self.lookup(v)
            if lab:
                return lab, "elong"
        for v in [w] + elongation_variants(w):
            m = self.morphology(v)
            if m:
                return "T", "morph:" + m
        return "O", ""


def load_resources(eng_path, tl_path, coll_path):
    def read_set(p):
        try:
            return {l.strip() for l in open(p, encoding="utf-8") if l.strip()}
        except FileNotFoundError:
            sys.exit(f"! Missing {p}. Put the three resource files next to "
                     f"this script (or rebuild with build_wordlists.py).")
    english, tagalog = read_set(eng_path), read_set(tl_path)
    collisions = {}
    try:
        with open(coll_path, encoding="utf-8") as f:
            next(f)
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 5:
                    collisions[parts[0]] = parts[4]
    except FileNotFoundError:
        sys.exit(f"! Missing {coll_path}.")
    print(f"Loaded {len(english)} English, {len(tagalog)} Tagalog words, "
          f"{len(collisions)} collision rows")
    return Classifier(english, tagalog, collisions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="reddit_philippines_comments_manual.csv")
    ap.add_argument("--text-column", default="body")
    ap.add_argument("--output", default="reddit_comments_langid.csv")
    ap.add_argument("--english", default="english_wordlist.txt")
    ap.add_argument("--tagalog", default="tagalog_wordlist.txt")
    ap.add_argument("--collisions", default="collision_table.tsv")
    a = ap.parse_args()

    clf = load_resources(a.english, a.tagalog, a.collisions)
    df = pd.read_csv(a.input)
    if a.text_column not in df.columns:
        sys.exit(f"! Column '{a.text_column}' not found: {list(df.columns)}")

    print(f"Classifying {len(df)} comments...")
    cols = {k: [] for k in ["english_pct", "tagalog_pct", "both_pct",
                            "other_pct", "n_tokens", "collision_pct",
                            "word_labels", "morph_tokens"]}
    pooled, notes = Counter(), Counter()

    for i, text in enumerate(df[a.text_column], start=1):
        toks = tokenize(text)
        if not toks:
            for k in cols:
                cols[k].append(None if k.endswith("pct") else
                               (0 if k == "n_tokens" else ""))
            continue
        res = [(w,) + clf.classify(w) for w in toks]
        n = len(res)
        c = Counter(l for _, l, _ in res)
        pooled.update(c)
        notes.update(nt for _, _, nt in res if nt)
        cols["english_pct"].append(c["E"] / n)
        cols["tagalog_pct"].append(c["T"] / n)
        cols["both_pct"].append(c["B"] / n)
        cols["other_pct"].append(c["O"] / n)
        cols["n_tokens"].append(n)
        cols["collision_pct"].append(sum(nt == "collision" for _, _, nt in res) / n)
        cols["word_labels"].append(" ".join(f"{w}/{l}" for w, l, _ in res))
        cols["morph_tokens"].append(" ".join(f"{w}:{nt.split(':')[1]}"
                                             for w, _, nt in res
                                             if nt.startswith("morph:")))
        if i % 2000 == 0:
            print(f"  ...{i}/{len(df)}")

    for k, v in cols.items():
        df[k] = v
    df.to_csv(a.output, index=False, quoting=csv.QUOTE_MINIMAL)

    tot = sum(pooled.values())
    print(f"\nDone. Wrote {a.output}")
    print("\nAverage per-comment distribution:")
    for k, name in [("english_pct", "English"), ("tagalog_pct", "Tagalog"),
                    ("both_pct", "Both"), ("other_pct", "Other")]:
        print(f"  {name:8s} {df[k].mean():.3f}")
    print(f"  (collision_pct, tokens in both lists before resolution: "
          f"{df['collision_pct'].mean():.3f})")
    print("\nPooled over all tokens (more stable than per-comment means):")
    for lab, name in [("E", "English"), ("T", "Tagalog"), ("B", "Both"), ("O", "Other")]:
        print(f"  {name:8s} {pooled[lab] / tot:.3f}")
    print(f"\nresolved by: elongation={notes['elong']}, "
          f"morph native={notes['morph:native']}, "
          f"morph affixed-loan={notes['morph:loan']}")


if __name__ == "__main__":
    main()

# Word-level language identification for Tagalog-English (Taglish) text

A transparent, dictionary-based scorer that labels each word of a Taglish text as **English (E)**, **Tagalog (T)**, **Both (B)** or **Other (O)**. It accompanies the paper:

> Juan Miguel J. Bawagan III. *Word-Level Language Identification for Tagalog-English Code-Switched Reddit Comments.* Submitted to ACM Transactions on Asian and Low-Resource Language Information Processing (TALLIP), 2026.

On a held-out sample of 1,264 words from r/Philippines comments, labelled by three annotators (Fleiss' kappa 0.943), the scorer agrees with the majority label at strict Cohen's kappa 0.880 and gives the wrong language on 0.5% of English or Tagalog words. See the paper for the full evaluation.

## Labels

| Label | Meaning |
|---|---|
| E | English |
| T | Tagalog, including Tagalog affixes on English roots (*binabash*, *nag-enjoy* → *nag* T + *enjoy* E) |
| B | Both: in both word lists and not settled by relative frequency; the scorer abstains |
| O | Other: names, laughter, unrecognized slang, noise |

## Contents

| File | What it is |
|---|---|
| `langid_scorer.py` | The scorer (the "final scorer" in the paper) |
| `english_wordlist.txt` | Frozen English word list (80,454 words) |
| `tagalog_wordlist.txt` | Frozen Tagalog word list (17,724 words) |
| `collision_table.tsv` | 135 words found in both lists: Zipf frequencies in English and Filipino, their difference, and the label used |
| `build_wordlists.py` | Script that built the three resource files |
| `tagalog_wordlist_ud.txt` | Raw Tagalog candidates (23,192 word forms and lemmas) extracted from UD-NewsCrawl; input to the builder |

No Reddit comment text, comment IDs or annotations are included.

## Usage

Requires Python 3 and pandas.

```
python3 -m pip install pandas
python3 langid_scorer.py --input comments.csv --text-column body --output labelled.csv
```

The three resource files must sit next to the script (or be given with `--english`, `--tagalog` and `--collisions`). The output adds per-comment shares (`english_pct`, `tagalog_pct`, `both_pct`, `other_pct`), `n_tokens`, `word_labels` (`word/L` pairs) and `morph_tokens`.

Example (invented sentences):

```
grabeee/T nag/T enjoy/E talaga/T ako/T sa/T concert/E kahit/T may/B traffic/E haha/O
binabash/T nila/T yung/T player/E pero/T ok/E lang/T
```

The scorer labels words without context and has no name detection. Shared words such as *may* and *at* stay B.

## Rebuilding the word lists

```
python3 -m pip install wordfreq==3.1.1 pyenchant
python3 build_wordlists.py --raw tagalog_wordlist_ud.txt
```

All 135 frequency pairs in `collision_table.tsv` reproduce with wordfreq 3.1.1. The PyEnchant dictionary version used for the English list was not recorded, so a rebuild may give a slightly different English list; scoring with the frozen files is exactly reproducible.

## Licences

- **Code** (`*.py`): MIT licence, see `LICENSE`.
- **Word lists and collision table** (`*.txt`, `*.tsv`): CC BY-SA 4.0, see `LICENSE-DATA.md`. They are derived from the UD Tagalog-NewsCrawl treebank (CC BY-SA 4.0) and from wordfreq data (CC BY-SA 4.0).

## Citation

If you use the scorer or the word lists, please cite the paper above, and the sources of the word lists:

- Aquino, A. A., Miranda, L. J. V., & Or, E. M. T. (2025). The UD-NewsCrawl Treebank: Reflections and Challenges from a Large-scale Tagalog Syntactic Annotation Project. *Proceedings of ACL 2025*, 7219–7239.
- Speer, R. (2022). rspeer/wordfreq: v3.0 (v3.0.2). Zenodo. https://doi.org/10.5281/zenodo.7199437

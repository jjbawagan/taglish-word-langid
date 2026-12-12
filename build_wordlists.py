"""
build_wordlists.py -- builds the three frozen resource files that
langid_scorer.py reads:

    english_wordlist.txt      frozen English word set
    tagalog_wordlist.txt   cleaned Tagalog word set
    collision_table.tsv       what to do with words that are in BOTH lists

WHAT CHANGED FROM EARLIER VERSIONS AND WHY (see the validation error analysis)
------------------------------------------------------------------
1. NO MORE LIVE ENGLISH DICTIONARY AT SCORING TIME. Earlier versions called PyEnchant
   both when building the Tagalog list and when scoring, but on different
   machines/backends, so words the filter removed as "English" (kami,
   parang, tamis...) were not English at scoring time and fell into
   "Other". Now the English dictionary is built ONCE, saved to a file,
   and used by both the builder and the scorer.

2. NO capitalize() CHECK. It flagged proper nouns ("Ganda", "Hindi") as
   English and removed real Tagalog words. Only lowercase matches count.

3. COLLISIONS ARE RESOLVED WITH RELATIVE FREQUENCY, NOT GUESSED.
   Many Tagalog function words are also valid English entries (pa, si, di,
   lang, mo, ka, para...). For every word in both lists we compare its
   frequency in English vs. Filipino text (wordfreq zipf scale):
        diff = zipf_fil - zipf_en
        diff >= +1.0  -> T   (Tagalog-dominant, e.g. pa, si, kami, parang)
        diff <= -1.0  -> E   (English-dominant, e.g. to)
        otherwise     -> B   (genuinely ambiguous, e.g. may, man, at, hay)
   The Filipino table contains plenty of Taglish, so absolute values are
   inflated; the DIFFERENCE is what discriminates. The result is written
   to collision_table.tsv so you can read it and override any row by hand.

4. `to` IS NO LONGER RESTORED AS TAGALOG (validation: 14 of 15 were English).

5. The Tagalog list is cleaned with the same rule: an English-valid raw
   word is dropped unless it is Tagalog-dominant (diff >= +1.0) or on the
   curated restore list from the manual review rounds 1-2.

SETUP
-----
    pip install wordfreq pyenchant        (pyenchant needs the enchant lib)

USAGE
-----
    python3 build_wordlists.py --raw tagalog_wordlist_ud.txt

Pre-built copies of all three output files are provided, so you only need
to run this to reproduce them or to change a threshold.
"""

import argparse
import re
import sys

from wordfreq import top_n_list, zipf_frequency

try:
    import enchant
except ImportError:
    enchant = None

ALPHA = re.compile(r"^[a-zñ]+$")

# Two-letter strings are only English if they are real two-letter English
# words. (Hunspell accepts many more, e.g. abbreviations like "mb", "ca".)
TWO_LETTER_ENGLISH = {
    "am", "an", "as", "at", "be", "by", "do", "go", "he", "hi", "if", "in",
    "is", "it", "me", "my", "no", "of", "oh", "ok", "on", "or", "so", "to",
    "up", "us", "we", "ah", "uh", "um", "ex", "eh", "ha", "ho", "ya", "yo",
    "ad", "ma", "pa", "pi", "id", "ox", "ow", "ew", "aw",
}
ONE_LETTER_ENGLISH = {"a", "i"}

# The raw UD extraction also contains abbreviation junk ("r", "bf", "gf",
# "tv", "pm", "jr"...). Tagalog words shorter than 3 letters are therefore
# only accepted from this whitelist of real Tagalog words.
TWO_LETTER_TAGALOG = set("o at ay ba di eh ha ho ka ko mo na ng ni no oo oy pa po sa si uy".split())

# Informal internet English that a standard dictionary lacks. Contractions
# appear WITHOUT apostrophes because the scorer strips apostrophes.
INTERNET_ENGLISH = set("""
dont doesnt didnt cant wont isnt arent wasnt werent hasnt havent hadnt
couldnt wouldnt shouldnt im ive ill id youre youve youll hes shes thats
whats theres theyre theyve weve lets gonna wanna gotta kinda sorta lemme
gimme tho thru ya yeah yep nope okay ok lol lmao lmfao rofl omg wtf wth
idk imo imho btw fyi tbh smh irl pls plz thx ty np nvm brb afk dm dms op
ofc ikr bc cuz u ur redditor redditors subreddit subreddits upvote
upvotes upvoted downvote downvotes downvoted mod mods
""".split())

# Words restored by hand in review rounds 1-2 (kept for continuity of the
# methodology). `to` is deliberately NOT here any more.
RESTORE_CURATED = set("""
aba apo asa at ate ba daw di din dun eh ha hay ho hoy ina ito ka kay kun
man mas may mo na ni no non o oo pa po raw san si tao una wag yon
hindi para lang noon sana akin pang halos kayo mali laban kong bang ding
ring pong kilos hiya biro turing peke piling dali gusto nina dating naming
plano segundo bola aral anim bale bolo poon
""".split())

# Informal Tagalog spellings and slang that a formal 2011 news treebank
# would not contain. Curated, NOT exhaustive -- describe it as such.
INFORMAL_TAGALOG = set("""
nmn lng nlng sya nya kya dyan jan yan yun yung tas pano bat ewan sakin sayo
samin satin sainyo kc kse pwede pwde pde gago gaga tanga bobo tangina taena
putangina pota lugaw ulupong pinas pinoy pinay bes beh teh charot oy uy
naku aray ayoko nako diba dba sna dto kelan sige kase kasi
""".split())

# Manual review of collision_table.tsv. Frequency-dominance mislabels a
# few Philippine-English words as Tagalog (the Filipino table is full of
# English media vocabulary) and cannot know about names. Every override was
# read by hand; this list is short on purpose and should be reported in
# the paper. Labels: E / T / B / O.
COLLISION_OVERRIDES = {}
for _w in """abs awardee brownout cellphone desperado emote endorser endorsers
             ere gab guesting noontime pedicab pesos pimples primetime
             saleslady showbiz sori taping tarpaulin tomboy tricycle""".split():
    COLLISION_OVERRIDES[_w] = "E"          # English / Philippine English
for _w in "arroyo baguio manila".split():
    COLLISION_OVERRIDES[_w] = "O"          # proper names (Other by convention)
for _w in "mayo papa".split():
    COLLISION_OVERRIDES[_w] = "B"          # genuinely used in both languages

DIFF_T = 1.0    # diff >= +1.0 -> Tagalog-dominant
DIFF_E = -1.0   # diff <= -1.0 -> English-dominant


def build_english(max_words, spell):
    words = set()
    for w in top_n_list("en", max_words):
        if not ALPHA.match(w):
            continue
        if len(w) == 1 and w not in ONE_LETTER_ENGLISH:
            continue
        if len(w) == 2 and w not in TWO_LETTER_ENGLISH:
            continue
        if spell is not None and not spell.check(w):
            continue
        words.add(w)
    words |= INTERNET_ENGLISH
    return words


def label_collision(w):
    ze, zf = zipf_frequency(w, "en"), zipf_frequency(w, "fil")
    diff = zf - ze
    lab = "T" if diff >= DIFF_T else ("E" if diff <= DIFF_E else "B")
    lab = COLLISION_OVERRIDES.get(w, lab)
    return ze, zf, diff, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="tagalog_wordlist_ud.txt",
                    help="raw UD-NewsCrawl extraction (one word per line)")
    ap.add_argument("--max-english", type=int, default=500000)
    args = ap.parse_args()

    spell = enchant.Dict("en_US") if enchant else None
    if spell is None:
        print("! pyenchant not available: English list will NOT be spell-"
              "validated (lower quality). pip install pyenchant")

    raw = {l.strip().lower() for l in open(args.raw, encoding="utf-8") if l.strip()}
    n_raw = len(raw)
    raw = {w for w in raw if len(w) >= 3 or w in TWO_LETTER_TAGALOG}
    print(f"dropped {n_raw - len(raw)} one/two-letter abbreviation entries from the raw list")
    english = build_english(args.max_english, spell)
    print(f"raw Tagalog candidates: {len(raw)}   English list: {len(english)}")

    tagalog, dropped, kept_collisions = set(), [], []
    for w in raw:
        if w not in english:
            tagalog.add(w)
            continue
        _, _, diff, _ = label_collision(w)
        if diff >= DIFF_T or w in RESTORE_CURATED:
            tagalog.add(w)
            kept_collisions.append((w, diff))
        else:
            dropped.append((w, diff))

    tagalog |= (RESTORE_CURATED | INFORMAL_TAGALOG)

    # collision table: every word that ended up in both lists
    both = sorted(w for w in tagalog if w in english)
    rows = [(w,) + label_collision(w) for w in both]
    with open("collision_table.tsv", "w", encoding="utf-8") as f:
        f.write("word\tzipf_en\tzipf_fil\tdiff\tlabel\n")
        for w, ze, zf, diff, lab in rows:
            f.write(f"{w}\t{ze:.2f}\t{zf:.2f}\t{diff:+.2f}\t{lab}\n")
    with open("english_wordlist.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(english)) + "\n")
    with open("tagalog_wordlist.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(tagalog)) + "\n")
    with open("dropped_from_tagalog.tsv", "w", encoding="utf-8") as f:
        for w, diff in sorted(dropped, key=lambda x: -x[1]):
            f.write(f"{w}\t{diff:+.2f}\n")

    n = {k: sum(1 for r in rows if r[4] == k) for k in "TEB"}
    print(f"Tagalog list: {len(tagalog)} words")
    print(f"  English-valid raw words dropped (English/ambiguous): {len(dropped)}"
          f"  -> dropped_from_tagalog.tsv (review the top of this file)")
    print(f"  words in BOTH lists: {len(rows)}  -> resolved T={n['T']} "
          f"E={n['E']} B={n['B']}  (collision_table.tsv)")


if __name__ == "__main__":
    main()

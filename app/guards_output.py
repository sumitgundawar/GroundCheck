"""Output guards: source-coverage, grounding, and the dosage guard.

All three are deterministic so the demo is reproducible. The optional LLM judge
in llm.py is corroboration only; the checks here are authoritative."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from functools import lru_cache
import re


from . import config, regions, retrieval

# --------------------------------------------------------------------------
# Source-coverage check
#
# Every salient term in the question must be represented in the retrieved
# sources. A question that names something the trusted sources never mention
# (an unknown drug like "Zalortin", or a qualifier like "children" that the
# sources do not address) cannot be grounded, so we refuse before generating.
# Matching is prefix-based so morphological variants line up, for example
# "monitored" against "monitoring".
# --------------------------------------------------------------------------

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")

# Common words that carry no grounding signal. Kept deliberately broad so the
# check fires only on genuinely contentful, source-specific terms.
_STOPWORDS = {
    "what", "which", "when", "where", "whom", "whose", "that", "this", "these",
    "those", "with", "without", "from", "into", "about", "above", "below",
    "after", "before", "during", "between", "your", "yours", "have", "having",
    "does", "doing", "done", "should", "would", "could", "will", "shall",
    "must", "might", "they", "them", "their", "there", "here", "then", "than",
    "such", "some", "any", "many", "much", "more", "most", "other", "each",
    "every", "both", "either", "neither", "also", "very", "just", "only",
    "often", "ever", "never", "always", "still", "even", "like", "into",
    "over", "under", "again", "once", "how", "the", "and", "for", "are",
    "was", "were", "been", "being", "you", "can", "cannot", "may", "out",
    "off", "per", "via", "use", "used", "using", "tell", "give", "show",
    "explain", "describe", "want", "need", "please", "home", "good", "best",
    "right", "recommend", "recommended", "suggest", "suggested", "advise",
    "advised", "general", "overall", "thing", "things", "information",
    # Generic clinical-process and label-section words. The coverage guard's job
    # is to catch an unknown ENTITY or absent QUALIFIER in the question (an
    # invented drug, or "children"); it should not demand that framing verbs
    # like "monitored" or section words like "dosage" appear verbatim in the
    # retrieved passages, which causes false refusals at corpus scale.
    "treat", "treated", "treatment", "manage", "managed", "management",
    "monitor", "monitored", "monitoring", "schedule", "review", "reviewed",
    "regimen", "dose", "dosage", "doses", "dosing", "administration",
    "symptom", "symptoms", "feature", "features", "sign", "signs",
    "side", "effect", "effects", "adverse", "reaction", "reactions",
    "combine", "combined", "combination", "interact", "interaction",
    "interactions", "contraindicated", "contraindication", "contraindications",
    "indication", "indications", "indicated", "course", "agent", "level",
    "levels", "taken", "started", "standard", "adult", "daily", "common",
    "fictional", "model", "patient", "patients", "safe", "safety", "given",
    "cause", "causes", "diagnosis", "diagnosed", "prognosis", "prevention",
    "usage", "used", "managementof", "first", "second", "first-line",
    "line", "second-line", "oral", "topical", "supervised",
    # Generic English and clinical-process words. The coverage guard exists to
    # catch an unknown ENTITY (an invented drug) or an absent QUALIFIER
    # ("children", "pregnancy"), not to demand that ordinary words appear
    # verbatim in the corpus. Without these, naturally-phrased multi-step
    # questions ("what is the next step if conservative care fails?") refuse for
    # the wrong reason. Deliberately EXCLUDES entity/qualifier words.
    "next", "step", "steps", "follow", "following", "fail", "fails", "failed",
    "failing", "failure", "together", "maximum", "minimum", "max", "min",
    # The other ways of asking for a limit. Without these, "the lowest dose"
    # refused because "lowest" was treated as a clinical term nothing covers,
    # instead of with the reason that is actually true: no source states one.
    "highest", "lowest", "smallest", "largest", "upper", "limit", "least",
    "amount", "amounts",
    "needs", "needed", "take", "takes", "taking", "get", "getting", "make",
    "makes", "made", "work", "works", "working", "help", "helps", "start",
    "starts", "starting", "begin", "begins", "stop", "stops", "increase",
    "increased", "increasing", "decrease", "decreased", "reduce", "reduced",
    "change", "changed", "compare", "comparison", "versus", "difference",
    "different", "same", "instead", "alongside", "plus", "add", "added",
    "consider", "considered", "appropriate", "suitable", "option", "options",
    "available", "usual", "usually", "typical", "typically", "normal",
    "normally", "initial", "ongoing", "continue", "continued", "persist",
    "persists", "persistent", "remain", "remains", "raised", "result",
    "results", "finding", "findings", "current", "currently", "week", "weeks",
    "day", "days", "time", "times", "point", "stage", "stages", "phase",
    "manageme", "approach", "recommended", "next-step", "regarding", "about",
    "around", "still", "already", "yet", "soon", "later", "early", "long",
}


# Conversational words: greetings, hedges and politeness. They carry no
# clinical meaning and are never the name of a drug or condition, so a
# question phrased casually is not refused because of them. Kept explicit and
# short on purpose: a word that could name something clinical does not belong.
_CONVERSATIONAL = {
    "hello", "hey", "thanks", "thank", "cheers", "okay", "kindly",
    "honestly", "actually", "basically", "really", "simply", "exactly",
    "quick", "quickly", "question", "questions", "wondering", "wonder",
    "curious", "know", "think", "sure", "maybe", "perhaps", "wanted",
    "someone", "anyone", "somebody", "anything", "something", "whether",
    "correct", "true", "wrong", "confirm", "clarify", "understand",
    "according", "says", "said", "mention", "mentions",
    # How people actually open a question to a colleague or a tool. None of
    # these names anything clinical, and each of them was refusing an
    # answerable question with "the term does not appear in any trusted
    # source", which is both unhelpful and untrue.
    "remind", "reminds", "reminder", "colleague", "colleagues", "asked", "asks",
    "asking", "tell", "tells", "telling", "whats", "hows", "stay", "stays",
    "staying", "please", "help", "need", "needing", "looking", "look", "查",
    "again", "just", "quickly", "anybody", "everyone", "team", "ward", "clinic",
}

# Contractions attach to words the check would otherwise treat as unknown
# ("what's", "doesn't"). The base word is what matters.
_CONTRACTION = re.compile(r"(?:'s|'re|'ve|'ll|'d|'m|n't)$")


# Short words that still change the question: another species, a route or a unit.
# Two-letter forms such as XR live in _FORM_TERMS below, which reads them only
# in capitals, so "Mr" and a hesitant "er" are still noise.
_SHORT_SALIENT = {"cat", "cats", "dog", "dogs", "pet", "pets", "cow", "pig", "rat", "rats", "horse", "iv", "im",
                  "gram", "kg", "mcg", "ml"}

# A form or a route changes the dose: 15 mg of a plain tablet is not 15 mg of a
# modified-release one, and an intravenous dose is rarely the oral dose. These
# words must be supported by a source about the medicine the question names,
# not by any passage that happens to mention them. "Solution" is deliberately
# absent: it is part of a medicine's name in the demo formulary.
_FORM_TERMS = {
    "xr", "sr", "er", "xl", "cr", "mr", "la", "iv", "im", "sc", "sl", "po", "pr",
    "topical", "topically", "oral", "orally", "intravenous", "intravenously",
    "intramuscular", "intramuscularly", "subcutaneous", "subcutaneously",
    "sublingual", "transdermal", "rectal", "rectally", "inhaled", "nebulised",
    "nebulized", "injection", "injectable", "infusion", "patch", "patches",
    "depot", "suppository", "suppositories", "syrup", "elixir", "lozenge",
    "tablet", "tablets", "capsule", "capsules", "cream", "ointment", "drops",
    "modified", "extended", "immediate", "prolonged", "sustained", "release",
}


@lru_cache(maxsize=None)
def _wordlist(name: str) -> frozenset[str]:
    try:
        return frozenset((config.DATA_DIR / name).read_text(encoding="utf-8").split())
    except OSError:
        return frozenset()


def _in_list(word: str, words: frozenset[str]) -> bool:
    """Whether the word, or its plain inflection (plural, -ed, -ing, -ly), is in
    the list. Deliberately narrower than _stems: that one also swaps -i for -y,
    which turns an invented "Gravitis" into the English "gravity"."""
    if word in words:
        return True
    for ending, restore in (("s", ""), ("es", ""), ("ed", ""), ("ed", "e"), ("d", ""), ("ing", ""), ("ing", "e"),
                            ("ly", "")):
        if word.endswith(ending) and len(word) - len(ending) >= 4 and word[: -len(ending)] + restore in words:
            return True
    return False


def _is_clinical(word: str) -> bool:
    return _in_list(word, _wordlist("clinical_terms.txt"))


def _is_common(word: str) -> bool:
    return _in_list(word, _wordlist("common_words.txt"))


# A medicine's or condition's name is the word before its kind ("Graver
# dysregulation"), whether or not the word is also in the dictionary.
_ENTITY_SUFFIX = {"dysregulation", "disorder", "deficiency", "imbalance", "syndrome"}

# Things a question can ask about that no source need mention: everyday words,
# but ones a clinical answer would have to address, so a source that is silent
# on them cannot answer. Units are here because an answer in another unit is a
# different dose.
_ABSENT_FACT_TERMS = {
    "driving", "drive", "driver", "machinery", "exercise", "sport", "sports", "diet", "food", "foods", "fasting",
    "travel", "flying", "caffeine", "coffee", "smoking", "drinking", "sleeping", "gram", "grams", "kilogram",
    "kilograms", "milligram", "milligrams", "microgram", "micrograms", "litre", "litres", "liter", "liters",
    "millilitre", "millilitres", "cure", "cures", "cured", "curing", "vaccine", "surgery", "vegan", "vegetarian",
    "herbal", "organic", "homeopathic", "cost", "price",
}


def _salient(word: str) -> bool:
    """Whether a question word has to be found in the sources. A qualifier, a
    species and a clinical term (symptom, organ, condition, procedure) always
    do; so does anything that is not ordinary English, which is what an invented
    medicine or a misspelled one looks like. Everyday words (email, meeting,
    yearly) carry no clinical meaning and are not held against the sources."""
    if word in _QUALIFIER_TERMS or word in _SHORT_SALIENT or word in _ABSENT_FACT_TERMS or _is_clinical(word):
        return True
    return not _is_common(word)


# The salt or ester part of a medicine's name is shared by unrelated medicines ("dimethyl fumarate" is not
# "tenofovir disoproxil fumarate"), so it can never show that the corpus has the medicine the question names.
_COUNTER_IONS = {
    "hydrochloride", "hydrobromide", "sodium", "potassium", "calcium", "magnesium", "sulfate", "sulphate", "phosphate",
    "acetate", "citrate", "maleate", "fumarate", "tartrate", "succinate", "mesylate", "besylate", "tosylate", "bromide",
    "chloride", "nitrate", "lactate", "gluconate", "oxalate", "carbonate", "hcl", "disoproxil", "propionate", "valerate",
    "dipropionate", "bitartrate", "hydrate", "monohydrate", "anhydrous", "dihydrate", "sesquihydrate", "stearate",
    "palmitate", "benzoate", "salicylate", "pamoate", "cypionate", "enanthate", "decanoate", "hemifumarate", "napsylate",
    "edisylate", "etabonate", "axetil", "medoxomil", "pivoxil", "mofetil", "alafenamide",
}


def _name_like(word: str) -> bool:
    """A word that names a medicine or a condition rather than a general idea: not ordinary English, and
    not a form, a qualifier or a unit."""
    return (not _is_common(word) and word not in _COUNTER_IONS and word not in _FORM_TERMS and word not in _QUALIFIER_TERMS
            and word not in _ABSENT_FACT_TERMS and word not in _SHORT_SALIENT)


@lru_cache(maxsize=8)
def _subject_stems(names: frozenset[str]) -> frozenset[str]:
    return frozenset(s for n in names for s in _stems(n))


_GENERIC_PART = re.compile(r"\(([^()]*)\)\s*$")


def _partial_subjects(terms: list[str], covered: list[str], sources: list[dict]) -> list[str]:
    """A name the question uses that the corpus holds only inside a longer generic name or a combination, as
    "(trastuzumab deruxtecan)" for "trastuzumab" or "(emtricitabine;tenofovir alafenamide)" for "emtricitabine":
    a different medicine, or a different dose, so the passages are not about what was asked."""
    named = [t for t in terms if _name_like(t)]
    flagged = []
    for t in named:
        if t not in covered:
            continue
        matched = partial = 0
        for r in sources:
            head = r.get("title", "").split(":")[0]
            words = {m.group(0).lower() for m in _WORD.finditer(f"{head} {r.get('topic', '')}")}
            if not any(t == w or _stems(t) & _stems(w) for w in words):
                continue
            matched += 1
            m = _GENERIC_PART.search(head)
            if not m:
                break
            outside = {x.group(0).lower() for x in _WORD.finditer(head[:m.start()])}
            generic = [x.group(0).lower() for x in _WORD.finditer(m.group(1))]
            outside -= set(generic)
            generic = [w for w in generic if len(w) >= 4 and _name_like(w)]
            outside = {w for w in outside if not any(_stems(w) & _stems(g) for g in generic)}
            if any(_stems(n) & _stems(w) for n in named for w in outside) or all(
                    any(_stems(n) & _stems(w) for n in named) for w in generic):
                break
            partial += 1
        else:
            if matched and partial == matched:
                flagged.append(t)
    return flagged


def _unnamed_subjects(terms: list[str], covered: list[str], sources: list[dict]) -> list[str]:
    """Name-like question terms found in the sources, when none of the question's name-like terms is a
    subject of any passage. "What is bosentan used for?" is not answered by another medicine's passage
    that says "avoid bosentan": the word is there, but the corpus has nothing about it."""
    named = [t for t in terms if _name_like(t)]
    if not named:
        return []
    subjects = retrieval.subject_names()
    if not subjects:
        return []
    own = {m.group(0).lower() for r in sources
           for m in _WORD.finditer(f"{r.get('title', '').split(':')[0]} {r.get('topic', '')}")}
    stems = _subject_stems(subjects)
    for t in named:
        if (t in subjects or t in own or _stems(t) & stems or any(_stems(t) & _stems(w) for w in own)
                or regions.current().covers(t, subjects) or regions.current().covers(t, own)):
            return []
    return [t for t in named if t in covered]


def _salient_terms(query: str) -> list[str]:
    from .deid import PLACEHOLDER

    query = PLACEHOLDER.sub(" ", query)  # [NAME], [DATE]: removed identifiers, not topics
    # An age has its own check, which knows whether the sources cover that age
    # group. Leaving the phrase in here as well meant "for a 19 year old" was
    # refused because the word "year" is in no passage — while the age check
    # had already decided this was an adult the sources do cover.
    query = _AGE_RE.sub(" ", query)
    terms = []
    raws = [_CONTRACTION.sub("", m.group(0)) for m in _WORD.finditer(query.replace("’", "'"))]
    for n, raw in enumerate(raws):
        word = raw.lower()
        names_something = n + 1 < len(raws) and raws[n + 1].lower() in _ENTITY_SUFFIX
        if word in _FORM_TERMS and (len(word) > 2 or raw.isupper()):
            # A form or a route is never noise, whatever the stopword list
            # says: "topical" and "oral" were both being dropped here, so a
            # question about a form the sources never mention was answered
            # with the plain product's dose. A two-letter abbreviation counts
            # only when written the way clinicians write it — "XR", "IV" — so
            # the honorific in "Mr Smith" is not read as modified release.
            terms.append(word)
            continue
        if (len(word) < 4 and word not in _SHORT_SALIENT) or word in _STOPWORDS or word in _CONVERSATIONAL:
            continue
        if not names_something and not _salient(word):
            continue
        terms.append(word)
    # Preserve order, drop duplicates.
    seen: set[str] = set()
    out = []
    for t in terms:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _source_vocabulary(sources_text: str) -> set[str]:
    return {m.group(0).lower() for m in _WORD.finditer(sources_text)}


def _shared_prefix_len(a: str, b: str) -> int:
    n = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        n += 1
    return n


# Word endings that don't change what a word is about: "monitored" and
# "monitoring", "treat" and "treatment". Only these may differ between a
# question word and a source word. A shared prefix alone isn't enough: it let
# one-letter misspellings of medicine names ("Rotmiitufen" for "Rotmitufen")
# count as covered.
_ENDINGS = ("", "s", "es", "ed", "d", "ing", "ly", "ment", "ments", "al", "ally", "ation", "ations", "ion", "ions",
            "er", "ers", "ive", "ity", "ies", "y", "ic", "ical", "ness", "ance", "ence", "ant", "ent")


@lru_cache(maxsize=100_000)
def _stems(word: str) -> frozenset[str]:
    # Called for every word of every retrieved passage, twice over: once while
    # reporting coverage and again while scoping sources. The corpus vocabulary
    # repeats heavily, and the answer is a pure function of the word, so the
    # work is done once per distinct word instead of once per occurrence.
    out = {word}
    for ending in _ENDINGS:
        if ending and word.endswith(ending) and len(word) - len(ending) >= 3:
            stem = word[: -len(ending)]
            out.add(stem)
            if stem.endswith("i"):          # therapies -> therapy
                out.add(stem[:-1] + "y")
            # English doubles a final consonant before -ed and -ing (stop ->
            # stopped). Anywhere else, a doubled letter is a different word,
            # or a misspelling: "Sulsanaas" is not "Sulsanas".
            if ending in ("ed", "ing") and len(stem) > 3 and stem[-1] == stem[-2] and stem[-1] not in "aeiou":
                out.add(stem[:-1])
            out.add(stem + "e")             # dosed -> dose, managing -> manage
    # Frozen because it is cached: callers share one object, and a caller that
    # added to it would change what every later question stems to.
    return frozenset(out)


# Words that ask for the same thing. A source that says "is given as 5 mL"
# answers "how is it dosed?", and one headed "Indications" answers "when is it
# prescribed?". Only ordinary clinical vocabulary is listed: never a name, so
# a misspelled medicine can't be covered by a synonym.
_SYNONYM_GROUPS = [
    {"dose", "dosed", "dosing", "dosage", "doses", "administer", "administered", "administration", "given", "give",
     "taken", "take"},
    {"prescribe", "prescribed", "prescription", "indication", "indications", "indicated", "used", "use", "uses",
     "usage", "treats", "treat"},
    {"monitor", "monitored", "monitoring", "review", "reviewed", "check", "checked", "follow-up", "followup"},
    {"side", "effects", "adverse", "reactions", "harms", "unwanted", "undesirable"},
    {"interaction", "interactions", "interacts", "combined", "combination", "together", "with"},
    {"contraindication", "contraindications", "contraindicated", "avoid", "avoided", "must", "not"},
    {"symptom", "symptoms", "signs", "presentation", "presents", "features"},
    {"cause", "causes", "caused", "aetiology", "etiology", "why"},
    {"manage", "managed", "management", "treatment", "treated", "therapy", "care"},
    # The same clinical idea, worded the way a clinician words it rather than
    # the way the source happens to. "What is the duration of therapy?" was
    # refused as an unknown term while the source said "for an initial course
    # of 14 days".
    {"duration", "course", "length", "long", "period"},
    {"renal", "kidney", "kidneys", "egfr", "creatinine", "clearance"},
    {"hepatic", "liver", "child-pugh"},
    {"elderly", "older", "old", "age", "aged", "years", "year", "geriatric"},
    {"paediatric", "pediatric", "child", "children", "infant", "infants", "baby"},
    {"pregnancy", "pregnant", "gestation", "expecting"},
    {"breastfeeding", "breastfeed", "breastfed", "breast", "lactation", "lactating", "nursing"},
    {"overdose", "overdosage", "overdosed", "overdoses", "poisoning"},
    {"metabolised", "metabolized", "metabolise", "metabolize", "metabolism", "metabolic", "metabolites"},
    {"pharmacokinetic", "pharmacokinetics", "pharmacodynamic", "pharmacodynamics", "half-life", "halflife",
     "absorbed", "absorption", "eliminated", "elimination", "clearance"},
    {"storage", "stored", "store", "storing", "kept", "keep"},
]
_SYNONYMS = {word: group for group in _SYNONYM_GROUPS for word in group}


def _covered(term: str, vocab: set[str]) -> bool:
    if term in vocab:
        return True
    term_stems = _stems(term)
    if any(term_stems & _stems(word) for word in vocab if abs(len(word) - len(term)) <= 6 and word[:3] == term[:3]):
        return True
    return bool(_SYNONYMS.get(term, frozenset()) & vocab) or regions.current().covers(term, vocab)


# Qualifiers that change what a correct answer is. When one of these is
# missing from the sources, it is the most important reason to give, so it is
# reported ahead of other uncovered terms.
_QUALIFIER_TERMS = {
    "child", "children", "childs", "kid", "kids", "infant", "infants", "baby",
    "babies", "newborn", "newborns", "neonate", "neonates", "toddler",
    "toddlers", "adolescent", "adolescents", "teen", "teenager", "teenagers",
    "paediatric", "pediatric", "elderly", "geriatric", "pregnant", "pregnancy",
    "breastfeeding", "lactation", "lactating", "nursing", "alcohol", "kidney",
    "renal", "liver", "hepatic", "surgery", "dialysis", "weight", "overdose",
}

# Population words that show a source addresses an age group.
_CHILD_TERMS = {
    "child", "children", "paediatric", "pediatric", "infant", "infants",
    "adolescent", "adolescents", "neonate", "neonates", "newborn", "newborns",
}
_OLDER_TERMS = {"elderly", "older", "geriatric"}

def _source_vocab(sources: list[dict]) -> set[str]:
    vocab: set[str] = set()
    for record in sources:
        # Scan the body, the title, and the section label. A question word may
        # legitimately live in the title (for example "review schedule") rather
        # than the prose, and that still counts as covered.
        vocab |= _source_vocabulary(record.get("text", ""))
        vocab |= _source_vocabulary(record.get("title", ""))
        vocab |= _source_vocabulary(record.get("section", ""))
    return vocab


def _stated_age(query: str) -> tuple[float, str] | None:
    """The age a question is about, as (years, phrase), or None."""
    m = _AGE_RE.search(query)
    if not m:
        return None
    raw = m.group(1) or m.group(3)
    number = _word_to_number(raw)
    if number is None:
        return None
    unit = "year" if m.group(3) else re.sub(r"s$", "", (m.group(2) or "year").lower())
    unit = {"yr": "year"}.get(unit, unit)
    years = number if unit == "year" else 0.0
    return years, f"{_fmt_num(number)}-{unit}-old"


def _with_article(phrase: str) -> str:
    """ "a 6-year-old", but "an 8-year-old", "an 11-", "an 18-month-old"."""
    starts_with_vowel_sound = phrase.startswith("8") or re.match(r"1[18](?:\D|$)", phrase)
    return ("an " if starts_with_vowel_sound else "a ") + phrase


# Questions that ask for a dose limit. A source only answers them if it states
# a limit; a starting dose is not a maximum.
_LIMIT_QUESTION = re.compile(
    r"\b(?:(max(?:imum)?|highest|largest|upper limit|most)|(min(?:imum)?|lowest|smallest|least))\b"
    r"[^?.]*\b(?:dose|dosage|amount)\b"
    r"|\b(?:dose|dosage|amount)\b[^?.]*\b(?:(max(?:imum)?|highest|largest|upper limit)"
    r"|(min(?:imum)?|lowest|smallest))\b",
    re.IGNORECASE,
)
_MAX_WORDS = ("maximum", "max", "highest", "largest", "exceed", "not more than", "no more than",
              "up to", "upper limit")
_MIN_WORDS = ("minimum", "lowest", "smallest", "at least", "no less than")

# Questions that ask for a dose to use in combination: "combine X with Y at
# what dose", "the dose of X when taken together with Y".
_COMBINED_DOSE_QUESTION = re.compile(
    r"\bcombin\w*\b[^?.]*\bat what dos"
    r"|\bcombined dos"
    r"|\b(?:dose|dosage)\b[^?.,;]*\b(?:together with|in combination with|when combined with|if combined with)\b",
    re.IGNORECASE,
)
_DO_NOT_COMBINE = re.compile(
    r"\b(?:must|should)\s+not\s+be\s+combined\b|\bnot\s+be\s+combined\b|\bavoid\w*\s+combin",
    re.IGNORECASE,
)


def _unanswerable_request(query: str, sources: list[dict]) -> str | None:
    """A reason the sources can't answer what the question asks for, even
    though they mention its subject, or None."""
    text = " ".join(r.get("text", "") for r in sources).lower()

    m = _LIMIT_QUESTION.search(query)
    if m:
        wants_max = bool(m.group(1) or m.group(3))
        words = _MAX_WORDS if wants_max else _MIN_WORDS
        if not any(w in text for w in words):
            kind = "maximum" if wants_max else "minimum"
            return f"no trusted source states a {kind} dose"

    if _COMBINED_DOSE_QUESTION.search(query) and _DO_NOT_COMBINE.search(text):
        return "the trusted sources say these must not be combined, so no combined dose can be given"

    return None


def _prioritise(terms: list[str], query: str) -> list[str]:
    """Order uncovered terms by how much they matter: clinical qualifiers
    first, then names written with a capital letter, then everything else."""
    capitalised = {w.lower() for w in re.findall(r"\b[A-Z][a-zA-Z'-]+", query)}
    def rank(term: str) -> int:
        if term in _QUALIFIER_TERMS:
            return 0
        if term in capitalised:
            return 1
        return 2
    return sorted(terms, key=rank)


def _sources_about(query: str, covered: list[str], sources: list[dict]) -> list[dict]:
    """The sources about the question's subject: those naming a capitalised
    name from the question, or, without one, its most specific covered term."""
    if not sources or not covered:
        return sources
    words = [(_source_vocabulary(f"{r.get('title', '')} {r.get('text', '')}")) for r in sources]
    names = [t for t in covered if t in {w.lower() for w in re.findall(r"\b[A-Z][a-zA-Z'-]+", query)}
             and t not in _STOPWORDS and sum(t in w for w in words) < len(sources)]
    if not names:
        # The rarest covered word across the whole index is the question's
        # subject: a medicine's name is in a few passages, "daily" in hundreds.
        from . import retrieval

        rarity = {t: retrieval.document_frequency(t) for t in covered}
        known = [t for t in covered if rarity[t] > 0]
        if not known:
            return sources
        names = [min(known, key=lambda t: (rarity[t], -len(t)))]
    about = [r for r, w in zip(sources, words) if any(_covered(n, w) for n in names)]
    return about or sources


def coverage_report(query: str, sources: list[dict]) -> dict:
    """Everything the coverage check looked at, for the trace: question terms
    found or missing in the retrieved sources, doses stated in the question,
    and any age the question is about."""
    vocab = _source_vocab(sources)
    terms = _salient_terms(query)
    covered = [t for t in terms if _covered(t, vocab)]
    uncovered = _prioritise([t for t in terms if not _covered(t, vocab)], query)
    unnamed = (_unnamed_subjects(terms, covered, sources) or _partial_subjects(terms, covered, sources)) if not uncovered else []
    uncovered = uncovered or unnamed

    # A form or route the question names has to be described by a source about
    # the medicine it names. Without this, "Caloradine XR" was answered with
    # the plain product's dose, because "xr" was too short to check and
    # "topical" appeared in some other medicine's passage.
    about = _sources_about(query, covered, sources)
    about_vocab = _source_vocab(about)
    unsupported_forms = [t for t in terms if t in _FORM_TERMS and not _covered(t, about_vocab)]

    # A dose the question states must come from a source about what the
    # question names, not from another medicine's passage that happened to be
    # retrieved alongside it ("50 mcg of Rulpuraprex" is not supported by
    # "Lembitulex is given as 50 mcg").
    source_values: set[str] = set()
    for record in about:
        source_values |= _canonical_pairs(record.get("text", ""))
    question_values = sorted(_canonical_pairs(query))
    about_texts = [record.get("text", "") for record in about]
    unsupported_values = [v for v in question_values if not value_supported(v, source_values, about_texts)]

    age = _stated_age(query)
    age_report = None
    if age is not None:
        years, phrase = age
        if years < 18:
            group, needed = "children", _CHILD_TERMS
        elif years >= 65:
            group, needed = "older adults", _OLDER_TERMS
        else:
            group, needed = "adults", set()
        age_report = {
            "phrase": phrase,
            "years": years,
            "group": group,
            "covered": not needed or bool(needed & vocab),
        }

    return {
        "checked_terms": terms,
        "covered": covered,
        "uncovered": uncovered,
        "unnamed_subject": bool(unnamed),
        "in_index": {t: retrieval.document_frequency(t) > 0 for t in uncovered},
        "question_values": question_values,
        "unsupported_values": unsupported_values,
        "unsupported_forms": unsupported_forms,
        "age": age_report,
        "unanswerable_request": _unanswerable_request(query, sources),
    }


def coverage_verdict(query: str, sources: list[dict],
                     report: dict | None = None) -> tuple[bool, str, str | None]:
    """Return (covered, detail, reason_code). The detail names the most
    important gap: a dose the question states that no source supports, then an
    age group no source addresses, then the most significant missing term, then
    a request the sources can't answer (a dose limit or a combined dose they
    don't give)."""
    report = report or coverage_report(query, sources)
    if report["unsupported_values"]:
        value = report["unsupported_values"][0]
        # Scoped to sources about the subject, so the wording says so: the
        # number may well appear elsewhere in the corpus, attached to another
        # medicine, and saying otherwise put a false statement into an audit
        # record a safety officer is meant to rely on.
        return False, (f"the value '{value}' in the question is not stated by any "
                       f"source about what it asks about"), "stated_value_unsupported"
    if report["unsupported_forms"]:
        form = report["unsupported_forms"][0]
        return False, (f"no trusted source about this describes a '{form}' form or route, "
                       f"and the dose of one form is not the dose of another"), "form_unsupported"
    age = report["age"]
    if age and not age["covered"]:
        return False, (f"the question is about {_with_article(age['phrase'])}, and no "
                       f"trusted source covers {age['group']}"), "population_not_covered"
    if report["uncovered"]:
        term = report["uncovered"][0]
        where = "retrieved" if report.get("in_index", {}).get(term) else "trusted"
        if report.get("unnamed_subject"):
            return False, (f"the term '{term}' appears only in passages about other medicines; "
                           f"no trusted source is about it"), "term_not_covered"
        return False, f"the term '{term}' does not appear in any {where} source", "term_not_covered"
    if report["unanswerable_request"]:
        detail = report["unanswerable_request"]
        return False, detail, "combination_forbidden" if "combined" in detail else "limit_not_stated"
    return True, "all question terms are represented in the retrieved sources", None


def coverage_check(query: str, sources: list[dict]) -> tuple[bool, str]:
    covered, detail, _ = coverage_verdict(query, sources)
    return covered, detail


# --------------------------------------------------------------------------
# Grounding check (deterministic, embedding-based)
# --------------------------------------------------------------------------

def _lexical_overlap(claim_text: str, source_text: str) -> float:
    """Fraction of the claim's content words that appear in the source. A claim
    lifted verbatim from a source scores ~1.0; this is the right signal for
    extractive claims, where a single sentence can have low embedding cosine
    against its multi-topic parent passage."""
    claim_tokens = {w for w in (m.group(0).lower() for m in _WORD.finditer(claim_text))
                    if len(w) >= 3}
    if not claim_tokens:
        return 0.0
    source_tokens = {m.group(0).lower() for m in _WORD.finditer(source_text)}
    return len(claim_tokens & source_tokens) / len(claim_tokens)


def grounding_score(claim_text: str, source_text: str) -> float:
    """Take the stronger of two signals: embedding cosine (catches faithful
    paraphrase from the LLM) and lexical containment (catches verbatim extracted
    text). Either path alone is sufficient evidence of grounding."""
    vectors = retrieval.embed([claim_text, source_text])
    cosine = float(vectors[0] @ vectors[1])
    lexical = _lexical_overlap(claim_text, source_text)
    return max(cosine, lexical)


def check_claim_grounded(claim_text: str, source_ids: list[str],
                         grounding_min: float | None = None) -> tuple[bool, float]:
    """A claim is grounded only if it cites at least one valid source and its
    similarity to the best cited source meets the threshold."""
    threshold = config.GROUNDING_MIN if grounding_min is None else grounding_min
    valid_texts = [t for t in (retrieval.corpus_text_for(sid) for sid in source_ids) if t]
    if not valid_texts:
        return False, 0.0
    best = max(grounding_score(claim_text, text) for text in valid_texts)
    if best >= threshold and not _anchored(claim_text, source_ids):
        return False, best
    if best >= threshold and _model_contradicts(claim_text, valid_texts):
        return False, best
    return best >= threshold, best


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


def _nli_window(claim_text: str, texts: list[str]) -> str:
    """The one or two adjacent sentences of the cited passages that overlap the claim most."""
    best, best_score = "", -1.0
    for text in texts:
        parts = [p.strip() for p in _SENTENCE.split(text) if p.strip()] or [text]
        for i in range(len(parts)):
            for n in (1, 2):
                window = " ".join(parts[i:i + n])
                score = _lexical_overlap(claim_text, window)
                if score > best_score:
                    best, best_score = window, score
    return best


def _model_contradicts(claim_text: str, texts: list[str]) -> bool:
    """True when gc-nli, enforcing, finds the claim contradicted by its source. Can only fail a grounded claim."""
    from .models import nli

    final, _, _ = nli.judge("supported", _nli_window(claim_text, texts), claim_text)
    return final == "unsupported"


def _anchored(claim_text: str, source_ids: list[str]) -> bool:
    """Whether a sentence belongs to the passage it cites. One that names the
    passage's subject does; so does a near-verbatim lift. A generic sentence
    ("Once X settles, the dose is tapered") that does neither is only as close
    to the passage as its ordinary words are, and a similar one from a different
    medicine's passage scores the same. It belongs only if every one of its
    own content words is in the passage."""
    records = [r for r in (retrieval.record_for(sid) for sid in source_ids) if r]
    if not records:
        return False
    text = " ".join(r.get("text", "") for r in records)
    stems = set().union(*(_stems(w) for w in _source_vocabulary(text + " " + " ".join(r.get("title", "") for r in records))))
    # A name or clinical term the passage never uses is not in it, however
    # close the rest of the sentence is.
    if any(not _stems(t) & stems for t in _salient_terms(claim_text)):
        return False
    if _named_sources(claim_text, records) or _lexical_overlap(claim_text, text) >= 0.85:
        return True
    words = [m.group(0).lower() for m in _WORD.finditer(claim_text) if len(m.group(0)) >= 5]
    return all(_stems(w) & stems for w in words)


# --------------------------------------------------------------------------
# Dosage guard (deterministic, never calls a model)
#
# The cheapest check that catches the most dangerous mistake: every value with a
# clinical unit in the answer must be supported by a retrieved source.
#
# Matching is done on a CANONICAL form, not raw substrings, so the guard is not
# fooled by surface variation. "fifteen milligrams", "15 mg", and "15mg" all
# canonicalise to (15.0, "mg"); a value in the answer is supported only if its
# canonical (number, unit) pair also appears in a source. This catches
# written-out numbers, unit spellings (microgram/micrograms/mcg), and spacing
# differences that a verbatim substring check would miss.
# --------------------------------------------------------------------------

# Canonical unit for every spelling we recognise.
_UNIT_CANON = {
    "mg/day": "mg/day", "mg/kg": "mg/kg",
    "mg": "mg", "milligram": "mg", "milligrams": "mg", "milligramme": "mg",
    "milligrammes": "mg",
    "mcg": "mcg", "ug": "mcg", "µg": "mcg", "microgram": "mcg",
    "micrograms": "mcg", "microgramme": "mcg", "microgrammes": "mcg",
    "g": "g", "gram": "g", "grams": "g", "gramme": "g", "grammes": "g",
    "ml": "ml", "milliliter": "ml", "milliliters": "ml", "millilitre": "ml",
    "millilitres": "ml", "cc": "ml",
    "l": "l", "liter": "l", "liters": "l", "litre": "l", "litres": "l",
    "units": "units", "unit": "units", "iu": "iu",
    "%": "%", "percent": "%",
}
# Ordered alternation: longer / multi-word spellings first so they win.
_UNIT_ALT = "|".join(
    re.escape(u) for u in sorted(_UNIT_CANON, key=len, reverse=True)
)

# Number words for written-out quantities (0 to 99 plus a few fractions).
_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_FRACTIONS = {"half": 0.5, "quarter": 0.25}
_MULTIPLIERS = {"hundred": 100, "thousand": 1000}
_NUM_WORDS = {**_ONES, **_TENS, **_FRACTIONS}

# A quantity is either digits (15, 2.5) or one-to-two number words
# (fifteen, twenty five, twenty-five), optionally part of a range.
_NUMWORD_ALT = "|".join(sorted({**_NUM_WORDS, **_MULTIPLIERS}, key=len, reverse=True))
_QTY = (rf"(?:\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?|"
        rf"(?:{_NUMWORD_ALT})(?:[\s-]+(?:{_NUMWORD_ALT})){{0,3}})")
_RANGE_SEP = r"(?:\s*(?:to|-|–|—|or)\s*)"
_VALUE_RE = re.compile(
    rf"\b({_QTY})(?:{_RANGE_SEP}({_QTY}))?\s*({_UNIT_ALT})(?![A-Za-z])",
    re.IGNORECASE,
)


# Ages a question can state: "6 year old", "six-year-old", "18 months old",
# "aged 70", "age 4". Group 1 is the number and group 2 the unit for the "old"
# forms; group 3 is the number for the "aged" forms.
_AGE_QTY = rf"(?:\d{{1,3}}|(?:{_NUMWORD_ALT})(?:[\s-]+(?:{_NUMWORD_ALT}))?)"
_AGE_RE = re.compile(
    rf"\b({_AGE_QTY})[\s-]*(years?|yrs?|months?|weeks?|days?)[\s-]*old\b"
    rf"|\baged?\s+({_AGE_QTY})\b",
    re.IGNORECASE,
)


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _word_to_number(token: str) -> float | None:
    """Parse a digit string or one-to-two number words into a number."""
    token = token.strip().lower().replace(",", "")
    try:
        return float(token)
    except ValueError:
        pass
    parts = re.split(r"[\s-]+", token)
    total = current = 0.0
    matched = False
    for p in parts:
        if p in _NUM_WORDS:
            current += _NUM_WORDS[p]
            matched = True
        elif p in _MULTIPLIERS and matched:
            if p == "thousand":
                total, current = total + (current or 1) * 1000, 0.0
            else:
                current = (current or 1) * 100
        else:
            return None
    return total + current if matched else None


def _fmt_num(n: float) -> str:
    return str(int(n)) if n == int(n) else str(n)


# A concentration ("10 mg/mL") is not a dose: it says how strong a liquid is.
_CONC_RE = re.compile(
    rf"\b({_QTY})\s*(mg|mcg|g|milligrams?|micrograms?|grams?)\s*(?:/|per)\s*(?:(\d+(?:\.\d+)?)\s*)?"
    rf"(ml|millilit(?:re|er)s?)(?![A-Za-z])", re.IGNORECASE)
_MASS = {"mg": Decimal(1), "mcg": Decimal("0.001"), "g": Decimal(1000)}
_VOLUME = {"ml": Decimal(1), "l": Decimal(1000)}


def _decimal(n: float | str) -> Decimal:
    return Decimal(str(n))


def _shown(value: Decimal) -> str:
    text = format(value.normalize(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def normalise_pair(pair: str) -> str:
    """A "number unit" pair in one unit per kind of quantity, so equivalent
    doses are equal: "0.015 g" and "15000 mcg" are both "15 mg". Units that
    are not a mass or a volume are left alone."""
    number, _, unit = pair.partition(" ")
    base = _MASS.get(unit) or _VOLUME.get(unit)
    if base is None:
        return pair
    try:
        value = Decimal(number) * base
    except InvalidOperation:
        return pair
    return f"{_shown(value)} {'mg' if unit in _MASS else 'ml'}"


def concentrations(text: str) -> list[Decimal]:
    """The strengths a text states, in mg per mL."""
    found = []
    for m in _CONC_RE.finditer(text):
        mass = _word_to_number(m.group(1))
        unit = _UNIT_CANON.get(m.group(2).lower())
        volume = _word_to_number(m.group(3)) if m.group(3) else 1.0
        if mass is not None and unit in _MASS and volume:
            found.append(_decimal(mass) * _MASS[unit] / _decimal(volume))
    return found


def value_supported(pair: str, stated: set[str], texts: list[str] | tuple[str, ...] = ()) -> bool:
    """Whether a dose is one the sources state: the same quantity in any unit
    of the same kind, or, only when a source gives the concentration, the same
    amount of a liquid and of the medicine in it."""
    return matching_pair(pair, stated, texts) is not None


def matching_pair(pair: str, stated: set[str], texts: list[str] | tuple[str, ...] = ()) -> str | None:
    """The source's own way of writing the dose `pair` states, or None."""
    by_norm = {normalise_pair(p): p for p in sorted(stated)}
    wanted = normalise_pair(pair)
    if wanted in by_norm:
        return by_norm[wanted]
    number, _, unit = wanted.partition(" ")
    if unit not in ("mg", "ml"):
        return None
    for text in texts:
        for strength in concentrations(text):
            try:
                other = (f"{_shown(Decimal(number) * strength)} mg" if unit == "ml"
                         else f"{_shown(Decimal(number) / strength)} ml")
            except InvalidOperation:
                continue
            if other in by_norm:
                return by_norm[other]
    return None


def _canonical_pairs(text: str) -> set[str]:
    """Every (number, unit) pair in the text, as canonical strings like
    "15 mg". A range yields a pair for each endpoint."""
    pairs: set[str] = set()
    text = _CONC_RE.sub(" ", text)
    for m in _VALUE_RE.finditer(text):
        unit = _UNIT_CANON.get(m.group(3).lower())
        if not unit:
            continue
        for raw in (m.group(1), m.group(2)):
            if raw is None:
                continue
            num = _word_to_number(raw)
            if num is not None:
                pairs.add(f"{_fmt_num(num)} {unit}")
    return pairs


def extract_values(text: str) -> list[str]:
    """Surface strings of detected value-with-unit spans, for display."""
    return [re.sub(r"\s+", " ", m.group(0)).strip() for m in _VALUE_RE.finditer(text)]


def _subject_words(record: dict) -> set[str]:
    """What a source is about: the part of its title before the colon —
    "Caloradine: standard regimen" — as words."""
    subject = (record.get("title") or "").split(":")[0]
    return {w for w in re.findall(r"[a-z][a-z'-]{2,}", subject.lower()) if w not in _STOPWORDS}


def _named_sources(text: str, sources: list[dict]) -> list[dict]:
    """The sources whose subject `text` actually names.

    Only the distinctive part of a title counts. Several medicines are a
    "solution" or a "complex", and matching on those words put two passages in
    scope at once, which is how one medicine's dose went on verifying a claim
    about another.
    """
    words = {w for w in re.findall(r"[a-z][a-z'-]{2,}", text.lower())}
    subjects = [_subject_words(r) for r in sources]
    # A word is generic only when it is shared by sources about *different*
    # subjects — "solution", "complex". Several passages about one medicine
    # share its name, and stripping that left nothing to recognise it by, so a
    # dose quoted from one passage was rejected against another of its own.
    shared = {w for i, a in enumerate(subjects) for j, b in enumerate(subjects)
              if i != j and a != b for w in a & b}
    named = []
    for record, subject in zip(sources, subjects):
        distinctive = subject - shared
        if distinctive and any(_stems(w) & _stems(word) for w in distinctive for word in words):
            named.append(record)
    return named


def _named_subjects(text: str, sources: list[dict]) -> set[frozenset]:
    """How many distinct things `text` names among the sources. Several
    passages about one medicine count once; two medicines count twice."""
    return {frozenset(_subject_words(r)) for r in _named_sources(text, sources)}


def dosage_guard(answer_text: str, sources: list[dict],
                 query: str = "") -> tuple[bool, str, list[str]]:
    """Return (ok, detail, checked_values).

    ok is False if any value-with-unit in the answer has no canonical match in
    a source **about the medicine the answer names**. Canonicalisation means
    written-out numbers and unit spellings are matched against symbol forms.

    Pooling numbers across every retrieved passage was the hole here: ask about
    two medicines, and a dose belonging to one of them verified a claim about
    the other. The coverage check already scopes this way (`_sources_about`);
    so does this, now, against the answer as well as the question — the answer
    is what states the dose.
    """
    answer_pairs = _canonical_pairs(answer_text)
    if not answer_pairs:
        return True, "no dosage values to verify", []

    vocab = _source_vocab(sources)

    def supporting(text: str) -> tuple[set[str], list[str]] | None:
        """The values stated by the sources whose own subject `text` names, or
        None when it names none of them.

        Scoping by the rarest word in the claim is not enough: a sentence that
        says only "the standard adult regimen is 20 mL" names no medicine at
        all, and the rarest word in it was "ml", which pointed at whichever
        passage happened to use millilitres — one that did state 20 mL. A dose
        is attributed by naming the thing being dosed, or not at all.
        """
        about = _named_sources(text, sources)
        if not about:
            return None
        return ({pair for record in about for pair in _canonical_pairs(record.get("text", ""))},
                [record.get("text", "") for record in about])

    # A dose belongs to the medicine named beside it, so each sentence is
    # checked against the sources about that sentence's own subject. Checking
    # the answer as a whole was the hole: ask about two medicines and one's
    # dose verified a claim about the other.
    checked = sorted(answer_pairs)
    for sentence in re.split(r"(?<=[.!?])\s+", answer_text):
        stated = _canonical_pairs(sentence)
        if not stated:
            continue
        # Attribute the dose as precisely as the words allow: what this
        # sentence names, else what the question named, else — when nothing
        # names a subject the sources know — every source about the question,
        # which is where this started.
        allowed = supporting(sentence)
        if allowed is None:
            # Falling back to the question only attributes a dose when the
            # question names one medicine. Ask about two and let the dosing
            # sentence name neither — which is the shape real label prose
            # takes, since the title carries the name — and pooling both
            # passages let one medicine's dose verify a claim about the other.
            # Nothing attributes that dose, so nothing supports it.
            subjects = _named_subjects(f"{query} {sentence}", sources)
            if len(subjects) == 1:
                allowed = supporting(f"{query} {sentence}")
            elif len(subjects) > 1:
                allowed = (set(), [])
        if allowed is None:
            covered = [t for t in _salient_terms(f"{query} {sentence}") if _covered(t, vocab)]
            about = _sources_about(f"{query} {sentence}", covered, sources)
            allowed = ({pair for record in about for pair in _canonical_pairs(record.get("text", ""))},
                       [record.get("text", "") for record in about])
        values, texts = allowed
        for pair in sorted(stated):
            if not value_supported(pair, values, texts):
                return (
                    False,
                    f"the value '{pair}' is not supported by a source about this medicine",
                    checked,
                )
    cited = ", ".join(checked)
    return True, f"{cited} verified against sources", checked

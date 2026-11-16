"""Vocabulary prompt and text post-filters for Whisper output. Stdlib only."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path

# --- vocabulary ------------------------------------------------------------


@dataclass
class Vocabulary:
    terms: list[str] = field(default_factory=list)
    # lower-case misspelling -> canonical term, from "Term: alias, alias" lines
    aliases: dict[str, str] = field(default_factory=dict)


def parse_vocabulary(text: str) -> Vocabulary:
    """One term per line; `#` starts a comment. Optional known misspellings
    after a colon: `Gaia: Gaya, Guyah`."""
    vocab = Vocabulary()
    seen = set()
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        term, _, alias_part = line.partition(":")
        term = term.strip()
        if term and term.lower() not in seen:
            seen.add(term.lower())
            vocab.terms.append(term)
        for alias in alias_part.split(","):
            alias = alias.strip().lower()
            if alias:
                vocab.aliases[alias] = term
    return vocab


def load_vocabulary(path: str | Path | None) -> Vocabulary:
    if path is None:
        return Vocabulary()
    path = Path(path)
    if not path.exists():
        return Vocabulary()
    return parse_vocabulary(path.read_text(encoding="utf-8"))


PROMPT_MAX_CHARS = 600  # Whisper keeps only the last ~223 prompt tokens


def build_prompt(vocab: Vocabulary) -> str | None:
    if not vocab.terms:
        return None
    terms: list[str] = []
    for t in vocab.terms:
        if len(", ".join(terms + [t])) > PROMPT_MAX_CHARS:
            break
        terms.append(t)
    return "Glossary: " + ", ".join(terms) + "."


# --- helpers ---------------------------------------------------------------

_WORD_RE = re.compile(r"[\w']+")


def normalize(text: str) -> str:
    """Lower-case words only, single spaces (for comparisons)."""
    return " ".join(_WORD_RE.findall(text.lower()))


# --- hallucination blacklist ----------------------------------------------

# Whole-segment matches (after normalize). These are the classic Whisper
# outputs on silence/noise, taken from subtitle training data.
HALLUCINATION_EXACT = {
    "thank you for watching",
    "thanks for watching",
    "thank you for watching and see you next time",
    "thank you so much for watching",
    "thanks for watching and see you next time",
    "please subscribe",
    "please subscribe to my channel",
    "like and subscribe",
    "don't forget to like and subscribe",
    "see you in the next video",
    "see you next time",
    "bye bye",
    "you",
    "the end",
    "music",
    "applause",
    "silence",
    "subtitles by the amara org community",
    "transcription by castingwords",
    "transcribed by otter ai",
}

# Substrings that are never real meeting speech; the whole segment is dropped.
HALLUCINATION_SUBSTR = (
    "amara org",
    "subtitles by",
    "subtitled by",
    "captions by",
    "transcribed by",
    "transcription by",
    "thank you for watching",
    "thanks for watching",
    "subscribe to my channel",
    "www ",
)

_NON_SPEECH_RE = re.compile(r"^[\s\W_]*$|^\s*[\[(][^\])]*[\])]\s*$|^[\s♪♫]+$")


def is_hallucination(text: str) -> bool:
    if _NON_SPEECH_RE.match(text):
        return True  # empty, punctuation only, "[Music]", "(laughs)", "♪"
    n = normalize(text)
    if n in HALLUCINATION_EXACT:
        return True
    return any(s in n + " " for s in HALLUCINATION_SUBSTR)


# --- repetition collapse ---------------------------------------------------


def collapse_repeats(text: str, max_n: int = 8, min_repeats: int = 3) -> str:
    """Collapse an n-gram repeated `min_repeats`+ times in a row to one copy
    ("we we we can" -> "we can", "go on. go on. go on." -> "go on.").
    Two-fold repeats ("no, no") are left alone: people say them."""
    tokens = text.split()
    if len(tokens) < min_repeats:
        return text
    keys = [normalize(t) for t in tokens]
    changed = True
    while changed:
        changed = False
        for n in range(max_n, 0, -1):
            i = 0
            while i + n * min_repeats <= len(tokens):
                gram = keys[i : i + n]
                if not any(gram):
                    i += 1
                    continue
                reps = 1
                while keys[i + reps * n : i + (reps + 1) * n] == gram:
                    reps += 1
                if reps >= min_repeats:
                    del tokens[i + n : i + reps * n]
                    del keys[i + n : i + reps * n]
                    changed = True
                i += 1
    return " ".join(tokens)


# --- prompt echo -----------------------------------------------------------


def is_prompt_echo(text: str, prompt: str | None) -> bool:
    """Whisper sometimes just repeats the initial prompt on quiet input."""
    if not prompt:
        return False
    n, p = normalize(text), normalize(prompt)
    if not n:
        return False
    if len(n.split()) >= 3 and n in p:
        return True
    return difflib.SequenceMatcher(None, n, p).ratio() >= 0.8


# --- low-confidence silence ------------------------------------------------


def is_low_confidence_silence(
    seg: dict, speech_overlap: float | None = None
) -> bool:
    """Drop segments Whisper itself flags as probably-silence, and segments
    that fall (almost) entirely outside VAD speech."""
    nsp = seg.get("no_speech_prob", 0.0) or 0.0
    lp = seg.get("avg_logprob", 0.0) or 0.0
    if nsp > 0.6 and lp < -1.0:
        return True
    if speech_overlap is not None:
        dur = max(seg["end"] - seg["start"], 1e-6)
        if speech_overlap / dur < 0.1:
            return True
    return False


# --- vocabulary correction -------------------------------------------------

# Short common words that must never be "corrected" into a vocabulary term.
_PROTECTED = {
    "gala", "gay", "guy", "guys", "gaga", "data", "protect", "protects",
    "cohesive", "cohesion", "coherent",
}

_TOKEN_RE = re.compile(r"^(\W*)([\w'-]+?)(\W*)$")


def _ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def correct_vocabulary(text: str, vocab: Vocabulary, cutoff: float = 0.84) -> str:
    """Fix near-misses of vocabulary terms with difflib.

    Handles single words ("Cohesiti" -> "Cohesity"), split compounds
    ("Data Protect" -> "DataProtect"), exact case ("cohesity"), and explicit
    aliases from vocabulary.txt. Words shorter than 4 letters and a small
    list of real English words are never changed.
    """
    if not vocab.terms or not text.strip():
        return text
    lookup = {t.lower(): t for t in vocab.terms}
    squashed = {re.sub(r"[\s-]", "", t.lower()): t for t in vocab.terms}
    lookup.update({k: v for k, v in vocab.aliases.items()})
    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        replaced = False
        for n in (3, 2, 1):  # longest match first
            if i + n > len(tokens):
                continue
            parts = [_TOKEN_RE.match(t) for t in tokens[i : i + n]]
            if not all(parts):
                continue
            # inner punctuation between words breaks a compound
            if n > 1 and any(p.group(3) for p in parts[:-1]):
                continue
            if n > 1 and any(p.group(1) for p in parts[1:]):
                continue
            lead, trail = parts[0].group(1), parts[-1].group(3)
            words = [p.group(2) for p in parts]
            possessive = ""
            if words[-1].lower().endswith("'s"):
                possessive, words[-1] = words[-1][-2:], words[-1][:-2]
            key = " ".join(words).lower()
            key_sq = "".join(words).lower().replace("-", "")
            term = lookup.get(key) or squashed.get(key_sq) or lookup.get(key_sq)
            if term is None and n == 1 and len(key_sq) >= 4 and key_sq not in _PROTECTED:
                best = max(
                    squashed.items(), key=lambda kv: _ratio(key_sq, kv[0]), default=None
                )
                if best and len(best[0]) >= 4 and _ratio(key_sq, best[0]) >= cutoff:
                    term = best[1]
            if term is None and n > 1:
                best = max(
                    squashed.items(), key=lambda kv: _ratio(key_sq, kv[0]), default=None
                )
                # compounds need a stricter match: two real words joined
                if best and _ratio(key_sq, best[0]) >= 0.92 and key_sq not in _PROTECTED:
                    term = best[1]
            if term is not None:
                out.append(f"{lead}{term}{possessive}{trail}")
                i += n
                replaced = True
                break
        if not replaced:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


# --- pipeline ----------------------------------------------------------------


def clean_text(text: str, vocab: Vocabulary) -> str:
    text = " ".join(text.split())
    text = collapse_repeats(text)
    return correct_vocabulary(text, vocab)

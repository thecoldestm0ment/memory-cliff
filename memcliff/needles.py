"""Needle (hidden fact) generators for scenarios S1, S2, S3 and S3c, and the S7 and S7h targets.

All randomness comes from `random.Random` seeded with a *string* built from
(seed, scenario, depth_idx, rep), so results are identical across Python runs
(the built-in `hash` is salted per process and must not be used).

Keys (and S1 answers) are drawn from a per-scenario permutation indexed by the
slot number `depth_idx * REPS + rep`, so the 25 slots of one scenario never share
a key or an S1 answer.

The S7 (multi-key) target is an S2 needle drawn under Scenario.S7: the same sentence,
question and key/value rules, but other keys and values, since the scenario is part of
every random string. Its distractors are made in `special_docs`.

The S7h (post-hoc batch 4) target is the S7 target of the same slot (its key, sentence
format and question) with a lowercase 32-hex value, as S3's, drawn under Scenario.S7H in
place of the 7-digit one. Its distractors (special_docs) are S7's with such values too.
"""
from __future__ import annotations

import copy
import itertools
import random
from dataclasses import dataclass

from memcliff.config import REPS, SEED, Scenario
from memcliff.tokenizer import Tokenizer


@dataclass(frozen=True)
class Needle:
    scenario: Scenario
    key: str
    value: str
    sentence: str
    question: str


# ---------------------------------------------------------------- word lists
# S1: subject = "<owner>'s <dish>", answer = ingredient (2-3 words).
# Owner, dish and ingredient pools share no word (checked by
# tests/test_needles.py::test_s1_pools_disjoint), so for every seed the answer
# never leaks into the subject or question.
_S1_OWNERS = (
    "Marta", "Oskar", "Ingrid", "Tobias", "Wren", "Dmitri", "Lucia", "Hamish",
    "Priya", "Anselm", "Greta", "Callum", "Noor", "Fenwick", "Odile", "Rafael",
    "Saoirse", "Bartholomew", "Yuki", "Leopold", "Imogen", "Casimir", "Thea",
    "Ezekiel", "Rosalind", "Matthias", "Philippa", "Cornelius",
)
_S1_DISHES = (
    "lentil soup", "harvest pie", "corn chowder", "barley stew", "rye bread",
    "bean goulash", "pumpkin risotto", "potato dumplings", "mushroom casserole",
    "apple tart", "chickpea curry", "oat porridge",
)
_S1_INGREDIENTS = (
    "smoked paprika", "toasted fennel seeds", "black cardamom", "saffron threads",
    "pickled ginger", "roasted sesame oil", "dried sumac", "tamarind paste",
    "white miso", "crushed juniper berries", "burnt honey", "preserved lemon peel",
    "candied orange zest", "brown butter", "star anise", "fermented chili paste",
    "wild thyme", "pink peppercorns", "maple syrup", "crumbled feta cheese",
    "toasted walnuts", "fresh tarragon", "anchovy butter", "rose water",
    "blackstrap molasses", "grated nutmeg", "lime pickle", "dried porcini",
)

# S2: place = "<area> <room>"
_S2_AREAS = ("north", "south", "east", "west", "upper", "lower", "old", "main")
_S2_ROOMS = (
    "boathouse", "greenhouse", "archive room", "server room", "garage",
    "workshop", "library annex", "gatehouse",
)

# S3: filename = "<a>_<b>.<ext>" (no hex-only strings, never matches a hash)
_S3_FIRST = ("orchard", "harbor", "quarry", "meadow", "lighthouse", "vineyard", "summit")
_S3_SECOND = ("ledger", "backup", "survey", "inventory", "snapshot", "manifest")
_S3_EXTS = ("zip", "tar.gz", "iso", "bin", "img", "pkg")

# S3c: club name = "<town> <activity> Club"; capitalised words that never occur
# in the (lowercase) motto vocabulary below.
_S3C_TOWNS = (
    "Ashford", "Bellmont", "Carrow", "Dunmore", "Elsworth", "Fairlie",
    "Glenrock", "Hollisbury",
)
_S3C_ACTIVITIES = ("Chess", "Rowing", "Cycling", "Archery", "Fencing", "Climbing")

# S3c motto grammar: clause = the [adj] [adj] NOUN VERB [adverb] [PREP the [adj] NOUN] [time]
_ADJECTIVES = (
    "quiet", "old", "small", "green", "silver", "narrow", "golden", "pale",
    "patient", "distant", "gentle", "crooked", "hollow", "bright", "steady",
    "weathered",
)
_NOUNS = (
    "river", "lantern", "bridge", "fox", "orchard", "tower", "meadow", "kettle",
    "heron", "chapel", "willow", "wagon", "harp", "valley", "beacon", "pebble",
    "garden", "ferry", "clock", "sparrow", "cottage", "hill",
)
_VERBS = (
    "runs", "rests", "waits", "drifts", "leans", "sleeps", "turns", "glows",
    "sings", "wanders", "stands", "hums",
)
_PREPOSITIONS = ("past", "near", "beside", "under", "behind", "toward", "across", "along")
_ADVERBS = ("slowly", "softly", "quietly", "gently", "rarely", "always", "calmly")
_TIMES = ("at dawn", "at dusk", "by night", "in winter", "in spring", "at noon")

_MAX_SUBJ_ADJS = 2
_MAX_OBJ_ADJS = 1
_MAX_PHRASE_ATTEMPTS = 200


# ---------------------------------------------------------------- helpers
def _rng(seed: int, scenario: Scenario, *parts: object) -> random.Random:
    return random.Random("|".join([str(seed), scenario.value, *map(str, parts)]))


def _slot(depth_idx: int, rep: int) -> int:
    return depth_idx * REPS + rep


def _pick(items: list, seed: int, scenario: Scenario, tag: str, slot: int):
    """Item `slot` of a seed-dependent permutation: distinct across slots."""
    perm = list(items)
    _rng(seed, scenario, tag).shuffle(perm)
    return perm[slot % len(perm)]


# ---------------------------------------------------------------- S1, S2, S3
def make_needle(scenario: Scenario, depth_idx: int, rep: int, seed: int = SEED) -> Needle:
    scenario = Scenario(scenario)
    rng = _rng(seed, scenario, depth_idx, rep)
    slot = _slot(depth_idx, rep)
    if scenario is Scenario.S1:
        owner = _pick(list(_S1_OWNERS), seed, scenario, "owners", slot)
        key = f"{owner}'s {rng.choice(_S1_DISHES)}"
        value = _pick(list(_S1_INGREDIENTS), seed, scenario, "values", slot)
        return Needle(scenario, key, value,
                      f"The secret ingredient in {key} is {value}.",
                      f"What is the secret ingredient in {key}?")
    if scenario in (Scenario.S2, Scenario.S7):   # S7: the S2 format, drawn under S7
        key = " ".join(_pick(list(itertools.product(_S2_AREAS, _S2_ROOMS)),
                             seed, scenario, "keys", slot))
        value = str(rng.randint(1_000_000, 9_999_999))
        return Needle(scenario, key, value,
                      f"The access code for the {key} is {value}.",
                      f"What is the access code for the {key}?")
    if scenario is Scenario.S3:
        a, b = _pick(list(itertools.product(_S3_FIRST, _S3_SECOND)), seed, scenario, "keys", slot)
        key = f"{a}_{b}.{rng.choice(_S3_EXTS)}"
        value = f"{rng.getrandbits(128):032x}"
        return Needle(scenario, key, value,
                      f"The checksum of {key} is {value}.",
                      f"What is the checksum of {key}?")
    if scenario is Scenario.S7H:   # the S7 target of the slot, its value redrawn under S7h
        s7 = make_needle(Scenario.S7, depth_idx, rep, seed)
        value = f"{rng.getrandbits(128):032x}"
        return Needle(scenario, s7.key, value,
                      f"The access code for the {s7.key} is {value}.", s7.question)
    raise ValueError(f"make_needle supports S1, S2, S3, S7, S7h only, not {scenario.value}")


# ---------------------------------------------------------------- S3c phrase
@dataclass
class _Clause:
    subj: str
    verb: str
    subj_adjs: list[str]
    adverb: str | None = None
    prep: str | None = None
    obj: str | None = None
    obj_adjs: list[str] | None = None
    time: str | None = None

    def render(self) -> str:
        words = ["the", *self.subj_adjs, self.subj, self.verb]
        if self.adverb:
            words.append(self.adverb)
        if self.prep:
            words += [self.prep, "the", *(self.obj_adjs or []), self.obj]
        if self.time:
            words.append(self.time)
        return " ".join(words)


class _PhraseBuilder:
    """Draws words without replacement so no word repeats inside one phrase."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.nouns = rng.sample(_NOUNS, len(_NOUNS))
        self.adjs = rng.sample(_ADJECTIVES, len(_ADJECTIVES))
        self.verbs = rng.sample(_VERBS, len(_VERBS))
        self.advs = rng.sample(_ADVERBS, len(_ADVERBS))
        self.times = rng.sample(_TIMES, len(_TIMES))

    def new_clause(self) -> _Clause:
        return _Clause(self.nouns.pop(), self.verbs.pop(), [])

    def _clause_opts(self, c: _Clause) -> list[str]:
        opts = []
        if len(c.subj_adjs) < _MAX_SUBJ_ADJS and self.adjs:
            opts.append("subj_adj")
        if c.adverb is None and self.advs:
            opts.append("adverb")
        if c.prep is None and self.nouns:
            opts.append("pp")
        if c.prep is not None and len(c.obj_adjs or []) < _MAX_OBJ_ADJS and self.adjs:
            opts.append("obj_adj")
        if c.time is None and self.times:
            opts.append("time")
        return opts

    @staticmethod
    def _capacity_words(c: _Clause) -> int:
        """Words the clause can still absorb (a lower bound on its tokens)."""
        cap = _MAX_SUBJ_ADJS - len(c.subj_adjs)
        cap += c.adverb is None
        cap += (3 + _MAX_OBJ_ADJS) if c.prep is None else _MAX_OBJ_ADJS - len(c.obj_adjs or [])
        cap += 2 if c.time is None else 0
        return cap

    def expansions(self, clauses: list[_Clause], gap: int) -> list[tuple[int, str]]:
        """Expansions of any clause, shuffled. A new clause is tried first when the
        existing clauses cannot absorb `gap` more words, otherwise last."""
        opts = [(i, o) for i, c in enumerate(clauses) for o in self._clause_opts(c)]
        self.rng.shuffle(opts)
        if self.nouns and self.verbs:
            room = sum(self._capacity_words(c) for c in clauses)
            if gap > room:
                opts.insert(0, (-1, "clause"))
            else:
                opts.append((-1, "clause"))
        return opts

    def apply(self, clauses: list[_Clause], opt: tuple[int, str]) -> list[_Clause]:
        """Return a new clause list with expansion `opt` applied (consumes no word)."""
        idx, kind = opt
        out = copy.deepcopy(clauses)
        if kind == "clause":
            out.append(_Clause(self.nouns[-1], self.verbs[-1], []))
            return out
        c = out[idx]
        if kind == "subj_adj":
            c.subj_adjs.insert(0, self.adjs[-1])
        elif kind == "adverb":
            c.adverb = self.advs[-1]
        elif kind == "pp":
            c.prep, c.obj, c.obj_adjs = self.rng.choice(_PREPOSITIONS), self.nouns[-1], []
        elif kind == "obj_adj":
            c.obj_adjs = [self.adjs[-1]]
        elif kind == "time":
            c.time = self.times[-1]
        return out

    def consume(self, opt: tuple[int, str]) -> None:
        kind = opt[1]
        if kind in ("subj_adj", "obj_adj"):
            self.adjs.pop()
        elif kind == "adverb":
            self.advs.pop()
        elif kind == "pp":
            self.nouns.pop()
        elif kind == "time":
            self.times.pop()
        elif kind == "clause":
            self.nouns.pop()
            self.verbs.pop()


def _render(clauses: list[_Clause]) -> str:
    return " and ".join(c.render() for c in clauses)


def _build_phrase(target: int, tok: Tokenizer, rng: random.Random) -> str | None:
    """One attempt: grow a grammatical phrase until it has exactly `target` tokens.
    Returns None if every remaining expansion would overshoot."""
    b = _PhraseBuilder(rng)
    clauses = [b.new_clause()]
    count = len(tok.tokenize(_render(clauses)))
    while count != target:
        if count > target:
            return None
        for opt in b.expansions(clauses, target - count):
            cand = b.apply(clauses, opt)
            n = len(tok.tokenize(_render(cand)))
            if n <= target:
                b.consume(opt)
                clauses, count = cand, n
                break
        else:
            return None
    return _render(clauses)


def make_phrase_needle(target_tokens: int, tok: Tokenizer, depth_idx: int, rep: int,
                       seed: int = SEED) -> Needle:
    """S3c: a grammatical motto whose token count under `tok` is `target_tokens`."""
    scenario = Scenario.S3C
    slot = _slot(depth_idx, rep)
    town, activity = _pick(list(itertools.product(_S3C_TOWNS, _S3C_ACTIVITIES)),
                           seed, scenario, "keys", slot)
    club = f"{town} {activity} Club"
    rng = _rng(seed, scenario, depth_idx, rep)
    for _ in range(_MAX_PHRASE_ATTEMPTS):
        phrase = _build_phrase(target_tokens, tok, rng)
        if phrase is not None:
            return Needle(scenario, f"the {club}", phrase,
                          f'The motto of the {club} is "{phrase}".',
                          f"What is the motto of the {club}?")
    raise ValueError(
        f"could not build a phrase of exactly {target_tokens} tokens "
        f"after {_MAX_PHRASE_ATTEMPTS} attempts (depth_idx={depth_idx}, rep={rep})")

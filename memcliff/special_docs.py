"""Special documents: S4 look-alike distractors, S7 and S7h multi-key distractors and S6
system logs.

S4 hides one "The access code for server-NNNN is DDDDDDD." sentence among many
sentences of the identical format (one per 256 body tokens, at least 4) spread
evenly through essay filler. S7 (multi-key, post-hoc) hides the S2-format target
"The access code for the <area> <room> is DDDDDDD." (needles.make_needle(Scenario.S7,
...)) in essay filler at its depth, and 7 sentences of the same format (other places,
unlike values) at the grid points k/7 (k = 0..7) other than the one nearest it. S7h
(post-hoc batch 4) is the S7 document of the same slot with lowercase 32-hex values in
place of the numbers: the same target key, distractor keys in the same order and depths,
and the same essays from the same start. S6 hides one sshd "Accepted publickey" line in a
public system log; the answer is the client IP address. The builders take the first
source to read, `start` (S4, S7, S7h: essay index, S6: non-blank log line); build_tasks
passes `haystack.slot_start(depth_idx, rep, number of sources)` (plus doc_shift for
essays), so the 25 slots read different parts of the essays or of the log, each slot the
same part at every length.

Like `needles.py`, all randomness comes from string-seeded `random.Random`, and
target keys/values are distinct across the 25 (depth_idx, rep) slots.
"""
from __future__ import annotations

import ipaddress
import itertools
import random
import re
from dataclasses import dataclass
from fractions import Fraction

from memcliff.config import DEPTHS, REPS, SEED, Scenario
from memcliff.haystack import Haystack, Insert
from memcliff.needles import _S2_AREAS, _S2_ROOMS, Needle, _rng, _slot
from memcliff.tokenizer import Tokenizer

_N_SLOTS = len(DEPTHS) * REPS
DISTRACTOR_EVERY = 256   # body tokens per S4 distractor
MIN_DISTRACTORS = 4
_N_SERVERS = 10_000      # server-0000 .. server-9999
_CODE_RANGE = range(1_000_000, 10_000_000)  # 7-digit access codes


# ---------------------------------------------------------------- S4
def _lookalike_sentence(key: str, value: str) -> str:
    return f"The access code for {key} is {value}."


def make_lookalike_needle(depth_idx: int, rep: int, seed: int = SEED) -> Needle:
    """S4 target: same sentence format as the distractors around it."""
    sc = Scenario.S4
    slot = _slot(depth_idx, rep) % _N_SLOTS
    key = f"server-{_rng(seed, sc, 'keys').sample(range(_N_SERVERS), _N_SLOTS)[slot]:04d}"
    value = str(_rng(seed, sc, "values").sample(_CODE_RANGE, _N_SLOTS)[slot])
    return Needle(sc, key, value, _lookalike_sentence(key, value),
                  f"What is the access code for {key}?")


def distractor_count(body_tokens: int) -> int:
    return max(MIN_DISTRACTORS, body_tokens // DISTRACTOR_EVERY)


def lookalike_distractors(target: Needle, body_tokens: int,
                          seed: int = SEED) -> tuple[list[Insert], tuple[str, ...]]:
    """(inserts, values): `distractor_count(body_tokens)` sentences of the target's
    format at evenly spread depths. Keys differ from each other and from the
    target key; values differ from each other and from the target value."""
    n = distractor_count(body_tokens)
    rng = random.Random(f"{seed}|{Scenario.S4.value}|distractors|{target.key}|{target.value}|{n}")
    target_num = int(target.key.removeprefix("server-"))
    nums = rng.sample([k for k in range(_N_SERVERS) if k != target_num], n)
    values = [str(v) for v in rng.sample(_CODE_RANGE, n + 1) if str(v) != target.value][:n]
    inserts = [(_lookalike_sentence(f"server-{k:04d}", v), (i + 0.5) / n)
               for i, (k, v) in enumerate(zip(nums, values))]
    return inserts, tuple(values)


def build_lookalike_document(essays: list[str], target: Needle, body_tokens: int,
                             depth: float, start: int, tok: Tokenizer, seed: int = SEED,
                             hay: Haystack | None = None) -> tuple[str, tuple[str, ...]]:
    """Essay filler of about `body_tokens` from essay `start` (cycling) with the target
    sentence at `depth` and look-alike distractors (`distractor_count(body_tokens)`)
    spread evenly. Returns (document, distractor values).

    `hay`, if given, is a prepared `Haystack(essays, tok)` reused across calls
    (keeps its token-count cache); `essays` is then not re-read."""
    hay = hay if hay is not None else Haystack(essays, tok)
    inserts, values = lookalike_distractors(target, body_tokens, seed)
    doc, _ = hay.build(target.sentence, body_tokens, depth, start, extra=inserts)
    return doc, values


# ---------------------------------------------------------------- S7
MULTIKEY_DISTRACTORS = 7                   # S7 distractor sentences per document
MULTIKEY_GRID = MULTIKEY_DISTRACTORS + 1   # grid points k / 7 (k = 0..7) of the body
MULTIKEY_PREFIX = 3                        # leading digits no distractor shares with the target


def _multikey_sentence(key: str, value: str) -> str:
    """The S2 sentence format (needles.make_needle), which the S7 target also has."""
    return f"The access code for the {key} is {value}."


def multikey_depths(depth: float) -> tuple[float, ...]:
    """Depths of the S7 distractors when the target is at `depth`: the grid points k/7
    (k = 0..7) except the one nearest `depth` (the smaller k on a tie, compared exactly),
    ascending."""
    last = MULTIKEY_GRID - 1
    near = min(range(MULTIKEY_GRID), key=lambda k: (abs(Fraction(depth) * last - k), k))
    return tuple(k / last for k in range(MULTIKEY_GRID) if k != near)


def multikey_distractors(target: Needle, depth: float,
                         seed: int = SEED) -> tuple[list[Insert], tuple[str, ...]]:
    """(inserts, values): MULTIKEY_DISTRACTORS sentences of the target's (S2) format at
    multikey_depths(depth), in that order, and their values in the same order. Keys are
    "<area> <room>" places other than the target's and each other's; values are 7-digit
    numbers different from each other, none starting with the target value's first
    MULTIKEY_PREFIX digits (unlike S4, the values do not look alike). Drawn from the seed and
    the target alone, so a slot has the same distractors at every length."""
    rng = random.Random(f"{seed}|{Scenario.S7.value}|distractors|{target.key}|{target.value}")
    places = [" ".join(p) for p in itertools.product(_S2_AREAS, _S2_ROOMS)]
    keys = rng.sample([p for p in places if p != target.key], MULTIKEY_DISTRACTORS)
    values: list[str] = []
    while len(values) < MULTIKEY_DISTRACTORS:
        v = str(rng.randrange(_CODE_RANGE.start, _CODE_RANGE.stop))
        if v[:MULTIKEY_PREFIX] != target.value[:MULTIKEY_PREFIX] and v not in values:
            values.append(v)
    inserts = [(_multikey_sentence(k, v), d)
               for k, v, d in zip(keys, values, multikey_depths(depth))]
    return inserts, tuple(values)


def build_multikey_document(essays: list[str], target: Needle, body_tokens: int,
                            depth: float, start: int, tok: Tokenizer, seed: int = SEED,
                            hay: Haystack | None = None) -> tuple[str, tuple[str, ...]]:
    """Essay filler of about `body_tokens` from essay `start` (cycling) with the S7 target
    sentence at `depth` and its distractors (multikey_distractors) at the other grid points,
    each at the sentence boundary nearest its depth, as any needle. Returns (document,
    distractor values in document order). `hay` as in build_lookalike_document."""
    hay = hay if hay is not None else Haystack(essays, tok)
    inserts, values = multikey_distractors(target, depth, seed)
    doc, _ = hay.build(target.sentence, body_tokens, depth, start, extra=inserts)
    return doc, values


# ---------------------------------------------------------------- S7h
def _with_value(sentence: str, old: str, new: str) -> str:
    """`sentence` (_multikey_sentence(key, old)) with its value `old` replaced by `new`."""
    tail = f" is {old}."
    if not sentence.endswith(tail):
        raise ValueError(f"{sentence!r} does not end with the value {old}")
    return sentence[:-len(tail)] + f" is {new}."


def multikey_hash_distractors(target: Needle, s7_target: Needle, depth: float,
                              seed: int = SEED) -> tuple[list[Insert], tuple[str, ...]]:
    """(inserts, values) of S7h: the distractors of `s7_target`, the S7 target of the S7h
    `target`'s slot (multikey_distractors: their keys, in that order, at those depths), each
    with a lowercase 32-hex value in place of its number, and these values in the same order.
    The values differ from each other and none starts with the target value's first
    MULTIKEY_PREFIX characters (so none is the target's). Drawn from the seed and the target
    alone, as S7's, so a slot has the same distractors at every length."""
    if target.key != s7_target.key:
        raise ValueError(f"the S7h target for the {target.key} needs the S7 target of its slot, "
                         f"not the one for the {s7_target.key}")
    s7_inserts, s7_values = multikey_distractors(s7_target, depth, seed)
    rng = random.Random(f"{seed}|{Scenario.S7H.value}|distractors|{target.key}|{target.value}")
    values: list[str] = []
    while len(values) < MULTIKEY_DISTRACTORS:
        v = f"{rng.getrandbits(128):032x}"
        if v[:MULTIKEY_PREFIX] != target.value[:MULTIKEY_PREFIX] and v not in values:
            values.append(v)
    inserts = [(_with_value(sentence, old, new), d)
               for (sentence, d), old, new in zip(s7_inserts, s7_values, values)]
    return inserts, tuple(values)


def build_multikey_hash_document(essays: list[str], target: Needle, s7_target: Needle,
                                 body_tokens: int, depth: float, start: int, tok: Tokenizer,
                                 seed: int = SEED,
                                 hay: Haystack | None = None) -> tuple[str, tuple[str, ...]]:
    """build_multikey_document for S7h: essay filler of about `body_tokens` from essay `start`
    (cycling) with the S7h target sentence at `depth` and multikey_hash_distractors(target,
    s7_target, depth) at the other grid points. Returns (document, distractor values in
    document order). `hay` as in build_lookalike_document."""
    hay = hay if hay is not None else Haystack(essays, tok)
    inserts, values = multikey_hash_distractors(target, s7_target, depth, seed)
    doc, _ = hay.build(target.sentence, body_tokens, depth, start, extra=inserts)
    return doc, values


# ---------------------------------------------------------------- S6
# Plausible service-account names a small company might have.
_LOG_USERS = (
    "svc-backup", "svc-monitor", "deploy-bot", "jenkins", "ansible", "gitlab-runner",
    "nagios", "zabbix", "prometheus", "grafana", "svc-billing", "svc-reports",
    "etl-loader", "rsync-mirror", "svc-ldap", "svc-mail", "buildkite", "svc-payroll",
    "svc-crm", "svc-invoice", "svc-hr", "svc-inventory", "svc-vpn", "svc-wiki",
    "svc-tickets", "svc-scanner", "svc-archive", "svc-ftp", "svc-dns", "svc-proxy",
    "svc-cache", "svc-queue", "svc-search", "svc-sync", "svc-audit", "svc-patch",
    "svc-batch", "svc-print", "svc-camera", "svc-erp",
)
# RFC 5737 documentation ranges only: never a real host.
_DOC_NETS = ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")
_DOC_IPS = tuple(str(h) for net in _DOC_NETS for h in ipaddress.ip_network(net).hosts())


# an IPv4-looking token not embedded in a longer dotted number
_IPV4 = re.compile(r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?!\.?\d)")


@dataclass(frozen=True)
class LogUsage:
    """Pool users and IPv4 addresses that occur in a source log."""
    users: frozenset[str] = frozenset()
    ips: frozenset[str] = frozenset()


def scan_log(log_lines: list[str]) -> LogUsage:
    """One pass over the log text: which pool users and which IPs it contains.
    Compute once per log and pass to `make_log_needle(used=...)`."""
    text = "\n".join(log_lines)
    users = frozenset(u for u in _LOG_USERS
                      if re.search(rf"(?<!\w){re.escape(u)}(?!\w)", text))
    return LogUsage(users, frozenset(_IPV4.findall(text)))


def make_log_needle(depth_idx: int, rep: int, seed: int = SEED,
                    log_lines: list[str] | None = None,
                    used: LogUsage | None = None) -> Needle:
    """S6 target: one sshd public-key login line; key = user, value = client IP.

    Users and IPs come from seed-dependent permutations indexed by slot. Users and
    IPs that occur in the source log are skipped (the next candidate of the
    permutation is used), keeping slots distinct. Pass `used=scan_log(lines)`
    when making many needles; `log_lines` alone scans the log on every call."""
    sc = Scenario.S6
    slot = _slot(depth_idx, rep)
    if used is None:
        used = scan_log(log_lines) if log_lines is not None else LogUsage()
    users = [u for u in _pick_perm(_LOG_USERS, seed, "users") if u not in used.users]
    ips = [ip for ip in _pick_perm(_DOC_IPS, seed, "ips") if ip not in used.ips]
    if slot >= min(len(users), len(ips)):
        raise ValueError(f"not enough unused S6 users/IPs for slot {slot}")
    user, ip = users[slot], ips[slot]
    rng = _rng(seed, sc, depth_idx, rep)
    pid, port = rng.randint(1000, 32767), rng.randint(1024, 65535)
    return Needle(sc, user, ip,
                  f"sshd[{pid}]: Accepted publickey for {user} from {ip} port {port} ssh2",
                  f"From which IP address did {user} log in with a public key?")


def _pick_perm(items: tuple[str, ...], seed: int, tag: str) -> list[str]:
    """Full seed-dependent permutation (the same order `needles._pick` indexes)."""
    perm = list(items)
    _rng(seed, Scenario.S6, tag).shuffle(perm)
    return perm


def build_log_document(log_lines: list[str], target_line: str, body_tokens: int,
                       depth: float, start: int, tok: Tokenizer,
                       hay: Haystack | None = None) -> str:
    """Log lines in order from non-blank line `start` (cycling) filling about
    `body_tokens`, with `target_line` at the line boundary nearest `depth`; joined by
    '\\n'. build_tasks passes start = `slot_start(depth_idx, rep, non-blank lines)`.

    The target line gets the syslog "Mon DD HH:MM:SS host " prefix of its
    neighbouring line (bare if the neighbours have none), so it has the shape of
    the lines around it. Its pid is not adjusted to the neighbours' (the needle
    sentence, hence the task, stays independent of the log). `hay`, if given, is
    a prepared `Haystack.from_lines(log_lines, tok)` reused across calls."""
    hay = hay if hay is not None else Haystack.from_lines(log_lines, tok)
    # one source per non-blank line: the filler for start index s begins at line s
    return hay.build(target_line, body_tokens, depth, start)[0]

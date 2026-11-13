"""Special documents: S4 look-alike distractors and S6 system logs.

S4 hides one "The access code for server-NNNN is DDDDDDD." sentence among many
sentences of the identical format (one per 256 body tokens, at least 4) spread
evenly through essay filler. S6 hides one sshd "Accepted publickey" line in a
public system log; the answer is the client IP address. Repetition r of an S6
document starts at log line r * N // REPS (N lines), i.e. in a different part of the log.

Like `needles.py`, all randomness comes from string-seeded `random.Random`, and
target keys/values are distinct across the 25 (depth_idx, rep) slots.
"""
from __future__ import annotations

import ipaddress
import random
import re
from dataclasses import dataclass

from memcliff.config import DEPTHS, REPS, SEED, Scenario
from memcliff.haystack import Haystack, Insert
from memcliff.needles import Needle, _rng, _slot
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
                             depth: float, rep: int, tok: Tokenizer, seed: int = SEED,
                             hay: Haystack | None = None) -> tuple[str, tuple[str, ...]]:
    """Essay filler of about `body_tokens` with the target sentence at `depth` and
    look-alike distractors (`distractor_count(body_tokens)`) spread evenly.
    Returns (document, distractor values).

    `hay`, if given, is a prepared `Haystack(essays, tok)` reused across calls
    (keeps its token-count cache); `essays` is then not re-read."""
    hay = hay if hay is not None else Haystack(essays, tok)
    inserts, values = lookalike_distractors(target, body_tokens, seed)
    doc, _ = hay.build(target.sentence, body_tokens, depth, rep, extra=inserts)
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


def log_start_line(rep: int, n_lines: int) -> int:
    """First log line of repetition `rep`: rep * n_lines // REPS, so the REPS repetitions
    start in different parts of the log (not at neighbouring lines)."""
    return rep * n_lines // REPS


def build_log_document(log_lines: list[str], target_line: str, body_tokens: int,
                       depth: float, rep: int, tok: Tokenizer,
                       hay: Haystack | None = None) -> str:
    """Log lines in order from line `log_start_line(rep, number of non-blank lines)`
    (cycling) filling about `body_tokens`, with `target_line` at the line boundary
    nearest `depth`; joined by '\\n'.

    The target line gets the syslog "Mon DD HH:MM:SS host " prefix of its
    neighbouring line (bare if the neighbours have none), so it has the shape of
    the lines around it. Its pid is not adjusted to the neighbours' (the needle
    sentence, hence the task, stays independent of the log). `hay`, if given, is
    a prepared `Haystack.from_lines(log_lines, tok)` reused across calls."""
    hay = hay if hay is not None else Haystack.from_lines(log_lines, tok)
    # one source per non-blank line: the filler for start index s begins at line s
    return hay.build(target_line, body_tokens, depth, log_start_line(rep, len(hay.sources)))[0]

"""Shared test helpers."""
from __future__ import annotations

import csv
import io
import random
from pathlib import Path

import pytest

# Synthetic Sysmon CSV (made-up values; the real data is GPL-3.0 and never committed)
SYSMON_TINY = Path(__file__).parent / "fixtures" / "sysmon_tiny.csv"


class CharTokenizer:
    """Fake tokenizer: one token per 3 characters (rounded up), fast on long documents."""

    def tokenize(self, text: str) -> list[int]:
        return [0] * ((len(text) + 2) // 3)

    def detokenize(self, ids: list[int]) -> str:
        raise NotImplementedError

    def apply_template(self, user_text: str) -> str:
        return f"<user>{user_text}</user>"


def synthetic_sysmon_csv(n_rows: int) -> str:
    """A made-up Sysmon CSV of `n_rows` events: process creations (EventID 1, even rows) and
    image loads of the same process (EventID 7, odd rows), every SHA256 and every
    (UtcTime, ProcessId, Image) different, so each process creation is an S8 candidate."""
    rng = random.Random(f"synthetic sysmon {n_rows}")

    def hx(n: int) -> str:
        return f"{rng.getrandbits(4 * n):0{n}X}"

    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["", "Channel", "CommandLine", "Computer", "EVTX_FileName", "EventID", "Hashes",
                "Image", "ImageLoaded", "ProcessID", "ProcessId", "SystemTime", "User",
                "UtcTime"])
    for i in range(n_rows):
        utc = f"2021-05-04 {i // 3600 % 24:02d}:{i // 60 % 60:02d}:{i % 60:02d}.{i % 1000:03d}"
        hashes = f"SHA1={hx(40)},MD5={hx(32)},SHA256={hx(64)},IMPHASH={hx(32)}"
        if i % 2 == 0:
            event_id, loaded, cmd = "1", "", f"tool{i // 2}.exe --job {i} --verbose"
        else:
            event_id, loaded, cmd = "7", f"C:\\Lab\\lib{i}.dll", ""
        w.writerow([str(i), "Microsoft-Windows-Sysmon/Operational", cmd, "WS02.lab.test",
                    "lab_synthetic.evtx", event_id, hashes, f"C:\\Lab\\tool{i // 2}.exe",
                    loaded, "1904", str(4000 + i // 2), f"{utc}100", "LAB\\erin", utc])
    return out.getvalue()


class WhitespaceTokenizer:
    """Fake tokenizer: one token per whitespace-separated word."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._words: list[str] = []

    def tokenize(self, text: str) -> list[int]:
        ids = []
        for word in text.split():
            if word not in self._vocab:
                self._vocab[word] = len(self._words)
                self._words.append(word)
            ids.append(self._vocab[word])
        return ids

    def detokenize(self, ids: list[int]) -> str:
        return " ".join(self._words[i] for i in ids)

    def apply_template(self, user_text: str) -> str:
        return f"<user>{user_text}</user>"


@pytest.fixture
def tok() -> WhitespaceTokenizer:
    return WhitespaceTokenizer()


_ESSAY_PARAGRAPHS = (
    "When I was young I thought the best way to learn was to read every book in "
    "the library. That turned out to be wrong. Most of what you learn comes from "
    "trying to make things and noticing where they break. A good teacher can "
    "save you years, but only if you are already working on something.",
    "Startups are a strange kind of company. They grow fast because they have to. "
    "If a startup grows slowly it usually dies, and the founders often do not "
    "notice until it is too late. The hardest part is deciding what to build.",
    "Writing is a way of thinking. You start with a vague idea and the act of "
    "putting it into words forces you to discover what you actually believe. "
    "Sometimes the essay ends up arguing the opposite of what you planned. That "
    "is usually a sign that you learned something.",
    "Cities send messages. Some tell you to be richer, others tell you to be "
    "smarter or more famous. You hear the message whether you want to or not. "
    "It is worth choosing a city whose message you would like to hear.",
)


@pytest.fixture
def essays() -> list[str]:
    """Four short English essays of two paragraphs each (ordinary sentences)."""
    p = _ESSAY_PARAGRAPHS
    return [f"{p[i]}\n\n{p[(i + 1) % len(p)]}" for i in range(len(p))]


_LOG_LINES = (
    "Dec 10 06:55:46 LabSZ sshd[24200]: reverse mapping checking getaddrinfo for host-77-41.example failed - POSSIBLE BREAK-IN ATTEMPT!",
    "Dec 10 06:55:46 LabSZ sshd[24200]: Invalid user webmaster from 173.234.31.186",
    "Dec 10 06:55:46 LabSZ sshd[24200]: input_userauth_request: invalid user webmaster [preauth]",
    "Dec 10 06:55:46 LabSZ sshd[24200]: pam_unix(sshd:auth): check pass; user unknown",
    "Dec 10 06:55:48 LabSZ sshd[24200]: Failed password for invalid user webmaster from 173.234.31.186 port 38926 ssh2",
    "Dec 10 06:55:48 LabSZ sshd[24200]: Connection closed by 173.234.31.186 [preauth]",
    "Dec 10 07:02:47 LabSZ sshd[24203]: Connection closed by 212.47.254.145 [preauth]",
    "Dec 10 07:07:38 LabSZ sshd[24206]: Invalid user test9 from 52.80.34.196",
    "Dec 10 07:07:38 LabSZ sshd[24206]: input_userauth_request: invalid user test9 [preauth]",
    "Dec 10 07:07:45 LabSZ sshd[24206]: Failed password for invalid user test9 from 52.80.34.196 port 36060 ssh2",
    "Dec 10 07:07:45 LabSZ sshd[24206]: Received disconnect from 52.80.34.196: 11: Bye Bye [preauth]",
    "Dec 10 07:08:28 LabSZ sshd[24208]: reverse mapping checking getaddrinfo for ns.example-isp.net [103.79.141.133] failed - POSSIBLE BREAK-IN ATTEMPT!",
    "Dec 10 07:08:28 LabSZ sshd[24208]: Invalid user deploy-bot from 103.79.141.133",
    "Dec 10 07:08:30 LabSZ sshd[24208]: Failed password for invalid user deploy-bot from 103.79.141.133 port 52115 ssh2",
    "Dec 10 07:11:42 LabSZ sshd[24224]: Accepted password for fztu from 119.137.62.142 port 49116 ssh2",
    "Dec 10 07:11:42 LabSZ sshd[24224]: pam_unix(sshd:session): session opened for user fztu by (uid=0)",
    "Dec 10 07:13:31 LabSZ CRON[24227]: pam_unix(cron:session): session opened for user root by (uid=0)",
    "Dec 10 07:13:31 LabSZ CRON[24227]: pam_unix(cron:session): session closed for user root",
    "Dec 10 07:13:43 LabSZ sshd[24229]: Did not receive identification string from 181.214.87.4",
    "Dec 10 07:21:53 LabSZ sshd[24241]: Invalid user admin from 116.31.116.24",
    "Dec 10 07:21:53 LabSZ sshd[24241]: input_userauth_request: invalid user admin [preauth]",
    "Dec 10 07:21:55 LabSZ sshd[24241]: Failed password for invalid user admin from 116.31.116.24 port 29160 ssh2",
    "Dec 10 07:21:55 LabSZ sshd[24241]: Disconnecting: Too many authentication failures for admin [preauth]",
    "Dec 10 07:27:50 LabSZ sshd[24245]: Accepted publickey for jenkins from 10.4.17.23 port 51744 ssh2",
    "Dec 10 07:27:50 LabSZ sshd[24245]: pam_unix(sshd:session): session opened for user jenkins by (uid=0)",
    "Dec 10 07:28:03 LabSZ sshd[24245]: pam_unix(sshd:session): session closed for user jenkins",
    "Dec 10 07:32:24 LabSZ sshd[24251]: Received disconnect from 5.188.10.180: 11: disconnected by user",
    "Dec 10 07:35:15 LabSZ sshd[24254]: Invalid user oracle from 112.95.230.3",
    "Dec 10 07:35:17 LabSZ sshd[24254]: Failed password for invalid user oracle from 112.95.230.3 port 55386 ssh2",
    "Dec 10 07:35:17 LabSZ sshd[24254]: Connection closed by 112.95.230.3 [preauth]",
    "Dec 10 07:42:49 LabSZ sshd[24260]: Invalid user ubnt from 61.177.172.47",
    "Dec 10 07:42:51 LabSZ sshd[24260]: Failed password for invalid user ubnt from 61.177.172.47 port 1052 ssh2",
    "Dec 10 07:51:15 LabSZ systemd[1]: Started Session 4182 of user fztu.",
    "Dec 10 07:58:02 LabSZ sshd[24270]: pam_unix(sshd:auth): authentication failure; logname= uid=0 euid=0 tty=ssh ruser= rhost=183.62.140.253 user=root",
    "Dec 10 07:58:04 LabSZ sshd[24270]: Failed password for root from 183.62.140.253 port 48244 ssh2",
    "Dec 10 07:58:04 LabSZ sshd[24270]: Received disconnect from 183.62.140.253: 11: Bye Bye [preauth]",
)


@pytest.fixture
def log_lines() -> list[str]:
    """Synthetic sshd/syslog lines (non-documentation IPs). Contains the service
    account names "jenkins" and "deploy-bot", which are in the S6 user pool."""
    return list(_LOG_LINES)

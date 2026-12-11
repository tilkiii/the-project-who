"""Fail when a commit carries assistant/bot attribution in its metadata.

Checked for every commit in the given revision range (default: all of HEAD):

* author and committer name/email must not contain "claude" or "anthropic";
* no "noreply" address is allowed, except
  - the maintainer's own GitHub noreply address (OWNER_EMAILS), and
  - GitHub's web-flow committer "GitHub <noreply@github.com>", used for
    commits made in the GitHub web UI, and only when the author is the
    maintainer;
* no "Co-Authored-By:" trailer may name a claude/anthropic/noreply identity
  (other than the maintainer's), and no "Claude-Session:" trailer may appear;
* with --require-owner, author and committer must be the maintainer (or the
  web-flow committer on a maintainer-authored commit).

Subject lines and message bodies are NOT matched against these words: earlier
commits legitimately name the LLM provider (e.g. "... as default provider").

Usage:
    python scripts/check_commit_hygiene.py [REV_RANGE ...] [--require-owner]
Exit code 0 when clean, 1 when any commit violates the rules.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass

ASSISTANT_IDENTITY = re.compile(r"claude|anthropic", re.IGNORECASE)
NOREPLY = re.compile(r"noreply", re.IGNORECASE)
OWNER_EMAILS = frozenset({"muctebaozdemir.59@gmail.com", "122787898+tilkiii@users.noreply.github.com"})
WEB_FLOW = ("GitHub", "noreply@github.com")
CO_AUTHOR_TRAILER = re.compile(r"^\s*co-authored-by\s*:(?P<who>.*)$", re.IGNORECASE | re.MULTILINE)
SESSION_TRAILER = re.compile(r"^\s*claude-session\s*:", re.IGNORECASE | re.MULTILINE)

SEP = "\x1f"
END = "\x1e"


@dataclass
class Commit:
    sha: str
    author_name: str
    author_email: str
    committer_name: str
    committer_email: str
    message: str


def is_owner(email: str) -> bool:
    return email.strip().lower() in OWNER_EMAILS


def is_web_flow(name: str, email: str) -> bool:
    return (name, email.strip().lower()) == WEB_FLOW


def identity_problem(name: str, email: str) -> str | None:
    if ASSISTANT_IDENTITY.search(name) or ASSISTANT_IDENTITY.search(email):
        return "assistant identity"
    if NOREPLY.search(email) and not is_owner(email):
        return "noreply address"
    return None


def commit_problems(commit: Commit, require_owner: bool = False) -> list[str]:
    problems: list[str] = []
    author_ok = is_owner(commit.author_email)

    reason = identity_problem(commit.author_name, commit.author_email)
    if reason:
        problems.append(f"author not allowed ({reason}): {commit.author_name} <{commit.author_email}>")
    elif require_owner and not author_ok:
        problems.append(f"author email {commit.author_email} is not the maintainer's")

    if is_web_flow(commit.committer_name, commit.committer_email):
        if not author_ok:
            problems.append("GitHub web-flow committer is only allowed on commits authored by the maintainer")
    else:
        reason = identity_problem(commit.committer_name, commit.committer_email)
        if reason:
            problems.append(f"committer not allowed ({reason}): {commit.committer_name} <{commit.committer_email}>")
        elif require_owner and not is_owner(commit.committer_email):
            problems.append(f"committer email {commit.committer_email} is not the maintainer's")

    for match in CO_AUTHOR_TRAILER.finditer(commit.message):
        who = match.group("who").strip()
        addr = who[who.find("<") + 1 : who.rfind(">")] if "<" in who and ">" in who else who
        if ASSISTANT_IDENTITY.search(who) or (NOREPLY.search(who) and not is_owner(addr)):
            problems.append(f"co-author trailer not allowed: Co-Authored-By: {who}")
    if SESSION_TRAILER.search(commit.message):
        problems.append("session trailer not allowed (Claude-Session:)")
    return problems


def read_commits(rev_args: list[str]) -> list[Commit]:
    fmt = SEP.join(["%H", "%an", "%ae", "%cn", "%ce", "%B"]) + END
    out = subprocess.run(
        ["git", "log", f"--format={fmt}", *rev_args, "--"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout
    commits = []
    for record in out.split(END):
        record = record.strip("\n")
        if not record:
            continue
        sha, an, ae, cn, ce, body = record.split(SEP, 5)
        commits.append(Commit(sha, an, ae, cn, ce, body))
    return commits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("revs", nargs="*", help="git log revision arguments (default: HEAD)")
    parser.add_argument("--require-owner", action="store_true", help="author and committer must be the maintainer")
    args = parser.parse_args(argv)

    commits = read_commits(args.revs or ["HEAD"])
    bad = 0
    for commit in commits:
        for problem in commit_problems(commit, args.require_owner):
            bad += 1
            print(f"{commit.sha[:10]}: {problem}", file=sys.stderr)
    if bad:
        print(f"Commit hygiene check FAILED: {bad} problem(s) in {len(commits)} commit(s).", file=sys.stderr)
        return 1
    print(f"Commit hygiene check passed for {len(commits)} commit(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

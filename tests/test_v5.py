"""v5 features: feedback-weighted recall, pinned blocks, declared identity,
anchors, and the harvest review-queue drainer.

FTS-only like the rest of the suite — none of these depend on embeddings.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from conftest import run_brain


def _save(db, title, content="body text here", **kw):
    args = ["save", "--type", kw.pop("type", "note"), "--title", title, "--content", content]
    for k, v in kw.items():
        args += [f"--{k.replace('_', '-')}", v]
    # BRAIN_ALLOW_SECRETS: tests seed "legacy" rows that already hold secrets.
    r = run_brain(db, *args, env_extra={"BRAIN_ALLOW_SECRETS": "1"})
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


# ── schema ──────────────────────────────────────────────────────────────────

def test_migrate_creates_v5_objects(db):
    conn = sqlite3.connect(db)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(memories)")}
    assert {"identity_key", "anchor"} <= cols
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"memory_feedback", "blocks"} <= tables
    conn.close()


# ── feedback-weighted recall ────────────────────────────────────────────────

def test_feedback_records_and_nets_out(db):
    uid = _save(db, "kubernetes ingress timeout root cause")
    r = run_brain(db, "feedback", uid, "up")
    assert r.returncode == 0 and "net +1" in r.stdout
    run_brain(db, "feedback", uid, "up")
    r = run_brain(db, "feedback", uid, "down", "--note", "actually misleading")
    assert "net +1" in r.stdout          # +1 +1 -1
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM memory_feedback").fetchone()[0] == 3
    conn.close()


def test_feedback_unknown_uid_errors(db):
    r = run_brain(db, "feedback", "nosuchuid1234", "up")
    assert r.returncode != 0


def test_feedback_appears_in_explain_only_when_present(db):
    uid = _save(db, "redis eviction policy allkeys-lru", "redis eviction policy notes")
    r = run_brain(db, "search", "redis eviction", "--explain", "--json", "--no-semantic")
    hit = json.loads(r.stdout)[0]
    assert hit["explain"]["feedback_net"] == 0
    assert hit["explain"]["feedback_bonus"] == 0.0

    run_brain(db, "feedback", uid, "up")
    r = run_brain(db, "search", "redis eviction", "--explain", "--json", "--no-semantic")
    hit = json.loads(r.stdout)[0]
    assert hit["explain"]["feedback_net"] == 1
    assert hit["explain"]["feedback_bonus"] > 0


def test_feedback_bonus_is_capped(db):
    """A brigaded memory must not be able to outrank real relevance."""
    uid = _save(db, "postgres vacuum tuning", "postgres vacuum tuning content")
    for _ in range(50):
        run_brain(db, "feedback", uid, "up")
    r = run_brain(db, "search", "postgres vacuum", "--explain", "--json", "--no-semantic")
    assert json.loads(r.stdout)[0]["explain"]["feedback_bonus"] <= 0.08


def test_downvote_demotes_but_does_not_hide(db):
    uid = _save(db, "flaky auth test quarantine", "flaky auth test quarantine content")
    for _ in range(5):
        run_brain(db, "feedback", uid, "down")
    r = run_brain(db, "search", "flaky auth quarantine", "--json", "--no-semantic")
    hits = json.loads(r.stdout)
    assert any(h["uid"] == uid for h in hits), "downvoted memory must still be findable"


# ── pinned core blocks ──────────────────────────────────────────────────────

def test_block_set_list_rm(db):
    r = run_brain(db, "block", "set", "persona", "Terse. No preamble.")
    assert r.returncode == 0
    r = run_brain(db, "block", "list")
    assert "persona" in r.stdout and "Terse" in r.stdout
    r = run_brain(db, "block", "rm", "persona")
    assert "removed" in r.stdout
    assert "no pinned blocks" in run_brain(db, "block", "list").stdout


def test_block_truncates_to_char_limit(db):
    run_brain(db, "block", "set", "big", "x" * 500, "--char-limit", "50")
    conn = sqlite3.connect(db)
    val = conn.execute("SELECT value FROM blocks WHERE label='big'").fetchone()[0]
    conn.close()
    assert len(val) == 50


def test_blocks_injected_into_context(db):
    _save(db, "deploy runbook for corena", "run bin/deploy then verify")
    run_brain(db, "block", "set", "rules", "Never push to main.")
    r = run_brain(db, "context", "deploy runbook", "--no-semantic")
    assert "## Pinned (brain)" in r.stdout and "Never push to main." in r.stdout
    r = run_brain(db, "context", "deploy runbook", "--no-semantic", "--no-blocks")
    assert "Pinned" not in r.stdout


def test_pinned_blocks_cannot_eat_more_than_half_the_budget(db):
    _save(db, "some matched memory", "matched memory content")
    for i in range(12):
        run_brain(db, "block", "set", f"b{i}", "y" * 300, "--char-limit", "300")
    r = run_brain(db, "context", "matched memory", "--budget", "200", "--no-semantic")
    pinned_chars = sum(len(ln) for ln in r.stdout.splitlines() if ln.startswith("- [b"))
    assert pinned_chars <= (200 * 4) // 2


def test_context_json_stays_a_list_with_pinned_flag(db):
    """Shape is load-bearing: agents already parse this as a list."""
    _save(db, "json shape memory", "json shape content")
    run_brain(db, "block", "set", "persona", "be terse")
    out = json.loads(run_brain(db, "context", "json shape", "--no-semantic", "--json").stdout)
    assert isinstance(out, list)
    assert out[0]["pinned"] is True and out[0]["type"] == "block"
    assert any(e.get("uid") for e in out)


# ── declared identity ───────────────────────────────────────────────────────

def test_identity_key_is_deterministic_and_namespaced(brain_mod):
    a = brain_mod.identity_key("note", "Corena Deploy Runbook")
    b = brain_mod.identity_key("note", "  corena   deploy runbook ")
    assert a == b, "normalization must make these the same key"
    assert brain_mod.identity_key("decision", "corena deploy runbook") != a
    assert brain_mod.identity_key("note", "") == ""


def test_identity_forces_update_over_similarity(db):
    first = _save(db, "corena deploy runbook", "step one: bin/deploy",
                  identity="corena deploy runbook")
    # Deliberately different wording — similarity alone would say "add".
    r = run_brain(db, "reconcile", "--type", "note",
                  "--title", "how we ship corena to production",
                  "--content", "totally different phrasing about shipping",
                  "--identity", "corena deploy runbook", "--no-semantic")
    packet = json.loads(r.stdout)
    assert packet["suggestion"] == "update"
    assert packet["target_uid"] == first
    assert "by declaration" in packet["reason"]


def test_identity_absent_leaves_behaviour_unchanged(db):
    """No --identity → the v4 path is untouched. Text must share NO tokens with
    the stored memory: in FTS-only mode any lexical neighbor has sim=None,
    which correctly routes to 'review' (existing v4 behaviour, not a v5 change)."""
    _save(db, "unrelated topic alpha", "kubernetes ingress annotations")
    r = run_brain(db, "reconcile", "--type", "note", "--title", "zqx wibble frobnicator",
                  "--content", "marmalade dirigible tuesday", "--no-semantic")
    assert json.loads(r.stdout)["suggestion"] == "add"


def test_identity_unique_among_live_memories(db):
    _save(db, "first holder", "a", identity="the one true fact")
    conn = sqlite3.connect(db)
    key = conn.execute(
        "SELECT identity_key FROM memories WHERE title='first holder'").fetchone()[0]
    assert key and key.startswith("note:")
    conn.close()


# ── anchors ─────────────────────────────────────────────────────────────────

def test_anchor_saved_and_grouped_in_context(db):
    _save(db, "corena ships on fridays", "corena release cadence", anchor="corena")
    _save(db, "corena uses vercel edge config", "corena acl storage", anchor="corena")
    _save(db, "falkor runs on ecs", "falkor infra", anchor="falkor")
    r = run_brain(db, "context", "corena falkor", "--no-semantic")
    assert "### corena" in r.stdout
    assert "### falkor" in r.stdout


def test_context_flat_when_nothing_anchored(db):
    _save(db, "plain memory one", "plain one")
    _save(db, "plain memory two", "plain two")
    r = run_brain(db, "context", "plain memory", "--no-semantic")
    assert "###" not in r.stdout


# ── review queue ────────────────────────────────────────────────────────────

def _queue(tmp_path, entries):
    p = tmp_path / "review.jsonl"
    p.write_text("".join(json.dumps(e) + "\n" for e in entries))
    return p


def _entry(title, sim, content="queued candidate content"):
    return {
        "candidate": {"type": "note", "title": title, "content": content,
                      "project": "p", "tags": ["t"], "abstract": "a"},
        "packet": {"suggestion": "review", "neighbors": [{"uid": "x", "sim": sim,
                                                          "title": "neighbor"}]},
    }


def test_review_empty_queue(db, tmp_path):
    p = tmp_path / "none.jsonl"
    r = run_brain(db, "review", "--file", str(p))
    assert r.returncode == 0 and "empty" in r.stdout


def test_review_summarises_buckets(db, tmp_path):
    p = _queue(tmp_path, [_entry("near dup", 0.95), _entry("ambiguous", 0.80),
                          _entry("looks new", 0.10)])
    r = run_brain(db, "review", "--file", str(p))
    assert "3 candidate(s)" in r.stdout
    assert "near-dup" in r.stdout and "ambiguous" in r.stdout


def test_review_skips_malformed_lines(db, tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps(_entry("good one", 0.5)) + "\n{not json\n")
    r = run_brain(db, "review", "--file", str(p))
    assert r.returncode == 0 and "1 candidate(s)" in r.stdout


def test_review_resolve_drop_removes_entry(db, tmp_path):
    p = _queue(tmp_path, [_entry("first", 0.5), _entry("second", 0.5)])
    r = run_brain(db, "review", "--file", str(p), "--resolve", "0", "--action", "drop")
    assert r.returncode == 0 and "1 left" in r.stdout
    remaining = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    assert len(remaining) == 1
    assert remaining[0]["candidate"]["title"] == "second"


def test_review_resolve_save_persists_memory(db, tmp_path):
    p = _queue(tmp_path, [_entry("promote me to a real memory", 0.5)])
    r = run_brain(db, "review", "--file", str(p), "--resolve", "0", "--action", "save")
    assert r.returncode == 0
    got = run_brain(db, "search", "promote me real memory", "--json", "--no-semantic")
    assert any("promote me" in h["title"] for h in json.loads(got.stdout))
    assert p.read_text().strip() == ""


def test_review_resolve_out_of_range(db, tmp_path):
    p = _queue(tmp_path, [_entry("only", 0.5)])
    assert run_brain(db, "review", "--file", str(p), "--resolve", "7",
                     "--action", "drop").returncode != 0


def test_review_clear_requires_yes(db, tmp_path):
    p = _queue(tmp_path, [_entry("a", 0.5), _entry("b", 0.5)])
    assert run_brain(db, "review", "--file", str(p), "--clear").returncode != 0
    assert len(p.read_text().splitlines()) == 2
    r = run_brain(db, "review", "--file", str(p), "--clear", "--yes")
    assert r.returncode == 0 and p.read_text().strip() == ""


def test_review_auto_dry_run_changes_nothing(db, tmp_path):
    p = _queue(tmp_path, [_entry("brand new unrelated fact xyzzy", 0.1)])
    before = p.read_text()
    r = run_brain(db, "review", "--file", str(p), "--auto", "--dry-run", "--no-semantic")
    assert r.returncode == 0 and "DRY RUN" in r.stdout
    assert p.read_text() == before


def test_review_auto_drops_exact_duplicates(db, tmp_path):
    """A queued candidate identical to a live memory is a dup, not a decision."""
    _save(db, "already known fact", "already known body")
    p = _queue(tmp_path, [_entry("already known fact", 0.99, content="already known body")])
    r = run_brain(db, "review", "--file", str(p), "--auto", "--no-semantic")
    assert r.returncode == 0
    assert "dropped 1" in r.stdout
    assert p.read_text().strip() == ""


def test_review_auto_drops_titleless_entries(db, tmp_path):
    p = _queue(tmp_path, [{"candidate": {"title": "  ", "content": "x"}, "packet": {}}])
    r = run_brain(db, "review", "--file", str(p), "--auto", "--no-semantic")
    assert "dropped 1" in r.stdout and p.read_text().strip() == ""


# ── durability judge (review --auto --judge) ────────────────────────────────

def _stub_claude(tmp_path, payload: str, exit_code: int = 0):
    """Fake `claude` that prints `payload` regardless of args."""
    import os
    import stat
    bindir = tmp_path / "stub-bin"
    bindir.mkdir(exist_ok=True)
    exe = bindir / "claude"
    exe.write_text(f"#!/bin/sh\ncat > /dev/null 2>&1 || true\n"
                   f"printf '%s' {json.dumps(payload)}\nexit {exit_code}\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return {"PATH": f"{bindir}:{os.environ['PATH']}"}


def _fresh(n):
    """n candidates with no lexical overlap with each other or the db."""
    words = ["zorble", "quimbly", "fnordic", "blivet", "gronk", "wibbly"]
    return [_entry(f"{words[i % len(words)]}{i} unique subject line", 0.05,
                   content=f"{words[i % len(words)]}{i} durable body detail")
            for i in range(n)]


def test_judge_drops_items_marked_junk(db, tmp_path):
    p = _queue(tmp_path, _fresh(3))
    verdicts = json.dumps([{"i": 0, "verdict": "junk"}, {"i": 1, "verdict": "usable"},
                           {"i": 2, "verdict": "junk"}])
    r = run_brain(db, "review", "--file", str(p), "--auto", "--judge", "--no-semantic",
                  env_extra=_stub_claude(tmp_path, verdicts))
    assert r.returncode == 0, r.stderr
    assert "saved 1" in r.stdout
    assert "durability judge" in r.stdout


def test_judge_dry_run_writes_nothing(db, tmp_path):
    p = _queue(tmp_path, _fresh(2))
    before = p.read_text()
    verdicts = json.dumps([{"i": 0, "verdict": "junk"}, {"i": 1, "verdict": "usable"}])
    r = run_brain(db, "review", "--file", str(p), "--auto", "--judge", "--dry-run",
                  "--no-semantic", env_extra=_stub_claude(tmp_path, verdicts))
    assert "DRY RUN" in r.stdout and p.read_text() == before


def test_judge_fails_safe_on_bad_json(db, tmp_path):
    """A model hiccup must never silently delete facts."""
    p = _queue(tmp_path, _fresh(2))
    r = run_brain(db, "review", "--file", str(p), "--auto", "--judge", "--dry-run",
                  "--no-semantic", env_extra=_stub_claude(tmp_path, "not json at all"))
    assert r.returncode == 0
    assert "would drop 0" in r.stdout and "save 2" in r.stdout


def test_judge_fails_safe_on_nonzero_exit(db, tmp_path):
    p = _queue(tmp_path, _fresh(2))
    r = run_brain(db, "review", "--file", str(p), "--auto", "--judge", "--dry-run",
                  "--no-semantic", env_extra=_stub_claude(tmp_path, "[]", exit_code=1))
    assert "would drop 0" in r.stdout and "save 2" in r.stdout


def test_judge_ignores_out_of_range_indices(db, tmp_path):
    """A model echoing bogus indices must not drop unrelated candidates."""
    p = _queue(tmp_path, _fresh(2))
    verdicts = json.dumps([{"i": 99, "verdict": "junk"}, {"i": -1, "verdict": "junk"}])
    r = run_brain(db, "review", "--file", str(p), "--auto", "--judge", "--dry-run",
                  "--no-semantic", env_extra=_stub_claude(tmp_path, verdicts))
    assert "would drop 0" in r.stdout and "save 2" in r.stdout


def test_auto_without_judge_does_not_call_llm(db, tmp_path):
    """No --judge → no model dependency at all (stub exits 1; must not matter)."""
    p = _queue(tmp_path, _fresh(2))
    r = run_brain(db, "review", "--file", str(p), "--auto", "--dry-run", "--no-semantic",
                  env_extra=_stub_claude(tmp_path, "boom", exit_code=1))
    assert r.returncode == 0 and "save 2" in r.stdout
    assert "durability judge" not in r.stdout


# ── v6: anchor is actually INDEXED (v5 stored it but indexed it nowhere) ────

def test_fts_does_not_index_anchor(db):
    """v8 reverses v6 on measured evidence.

    Indexing `anchor` was supposed to disambiguate dense clusters. Over 150
    real queries it did the opposite: recall@5 0.83 -> 0.82, vague-phrasing
    0.62 -> 0.60, 9 paired queries better and 16 worse. The anchor vocabulary
    collapsed onto project names (1390 memories anchored "citibot"), so it
    duplicated the already-indexed `project` column and fed a low-IDF token
    into BM25. The column stays for grouping; the index entry does not.
    """
    conn = sqlite3.connect(db)
    ddl = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name='memories_fts'").fetchone()[0]
    conn.close()
    assert "anchor" not in ddl


def test_anchor_reaches_embedded_chunk_text(brain_mod):
    texts = brain_mod.chunk_texts("some title", "some body", anchor="corena")
    assert all("corena" in t for t in texts)
    plain = brain_mod.chunk_texts("some title", "some body")
    assert all("corena" not in t for t in plain)


def test_anchor_backfill_sets_and_skips(db, tmp_path):
    _save(db, "alpha memory", "alpha body")
    _save(db, "beta memory", "beta body")
    verdicts = json.dumps([{"i": 0, "anchor": "Corena"}, {"i": 1, "anchor": None}])
    r = run_brain(db, "anchor", "--no-embed",
                  env_extra=_stub_claude(tmp_path, verdicts))
    assert r.returncode == 0, r.stderr
    assert "set 1 anchor" in r.stdout and "1 had no single entity" in r.stdout
    conn = sqlite3.connect(db)
    vals = [x[0] for x in conn.execute(
        "SELECT anchor FROM memories WHERE anchor IS NOT NULL")]
    conn.close()
    assert vals == ["corena"], "anchors must be normalized lowercase for cluster consistency"


def test_anchor_backfill_rejects_vague_buckets(db, tmp_path):
    """A wrong anchor is worse than none — it merges unrelated clusters."""
    _save(db, "gamma memory", "gamma body")
    for bad in ("general", "misc", "N/A"):
        r = run_brain(db, "anchor", "--no-embed",
                      env_extra=_stub_claude(tmp_path, json.dumps([{"i": 0, "anchor": bad}])))
        assert "set 0 anchor" in r.stdout, f"{bad!r} should be rejected"


def test_anchor_backfill_dry_run_writes_nothing(db, tmp_path):
    _save(db, "delta memory", "delta body")
    r = run_brain(db, "anchor", "--dry-run", "--no-embed",
                  env_extra=_stub_claude(tmp_path, json.dumps([{"i": 0, "anchor": "corena"}])))
    assert "would set 1" in r.stdout
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM memories WHERE anchor IS NOT NULL").fetchone()[0] == 0
    conn.close()


def test_anchor_backfill_fails_safe(db, tmp_path):
    _save(db, "epsilon memory", "epsilon body")
    r = run_brain(db, "anchor", "--no-embed", env_extra=_stub_claude(tmp_path, "garbage"))
    assert r.returncode == 0 and "1 left unanchored" in r.stdout


# ── secrets extraction ──────────────────────────────────────────────────────

FAKE_AWS = "AKIA" + "Q" * 16
FAKE_GH = "ghp_" + "z" * 30


def test_secrets_scan_reports_without_printing_values(db, tmp_path):
    _save(db, "aws runbook", f"use key {FAKE_AWS} for the dev account")
    r = run_brain(db, "secrets")
    assert r.returncode == 0
    assert "aws_access_key_id" in r.stdout
    assert FAKE_AWS not in r.stdout, "scan must never print the secret value"


def test_secrets_extract_moves_value_to_env_and_references_it(db, tmp_path):
    envf = tmp_path / "secrets.env"
    uid = _save(db, "aws runbook", f"use key {FAKE_AWS} for the dev account")
    r = run_brain(db, "secrets", "--extract", "--env-file", str(envf), "--no-embed")
    assert r.returncode == 0, r.stderr
    # value preserved in the env file
    assert FAKE_AWS in envf.read_text()
    assert oct(envf.stat().st_mode)[-3:] == "600"
    # content now references it, value gone
    got = run_brain(db, "get", uid).stdout
    assert FAKE_AWS not in got
    assert "${AWS_ACCESS_KEY_ID_1}" in got


def test_save_redacts_and_extract_scrubs_history(db, tmp_path):
    """Privacy/erasure: new saves never store a secret, and --extract leaves no
    copy in memory_versions or alterations.delta."""
    r = run_brain(db, "save", "--type=note", "--title=fresh", "--no-embed",
                  "--content", f"token {FAKE_GH} here")
    assert r.returncode == 0
    assert FAKE_GH not in run_brain(db, "get", r.stdout.strip()).stdout
    envf = tmp_path / "secrets.env"
    uid = _save(db, "legacy", f"key {FAKE_AWS} here")
    run_brain(db, "update", uid, "--replace", f"key {FAKE_AWS} v2",
              env_extra={"BRAIN_ALLOW_SECRETS": "1"})
    run_brain(db, "secrets", "--extract", "--env-file", str(envf), "--no-embed")
    raw = sqlite3.connect(db)
    for sql in ("SELECT content FROM memory_versions", "SELECT delta FROM alterations"):
        assert all(FAKE_AWS not in (x or "") for (x,) in raw.execute(sql))
    assert FAKE_AWS.encode() not in Path(db).read_bytes()


def test_secrets_same_value_gets_one_var(db, tmp_path):
    envf = tmp_path / "secrets.env"
    _save(db, "runbook one", f"key {FAKE_AWS} here")
    _save(db, "runbook two", f"same key {FAKE_AWS} again")
    run_brain(db, "secrets", "--extract", "--env-file", str(envf), "--no-embed")
    body = envf.read_text()
    assert body.count(FAKE_AWS) == 1, "one distinct value must map to one variable"
    assert "AWS_ACCESS_KEY_ID_2" not in body


def test_secrets_extract_is_idempotent(db, tmp_path):
    envf = tmp_path / "secrets.env"
    _save(db, "aws runbook", f"key {FAKE_AWS} here")
    run_brain(db, "secrets", "--extract", "--env-file", str(envf), "--no-embed")
    first = envf.read_text()
    r = run_brain(db, "secrets", "--extract", "--env-file", str(envf), "--no-embed")
    assert "no secret-looking values" in r.stdout
    assert envf.read_text() == first


def test_secrets_dry_run_changes_nothing(db, tmp_path):
    envf = tmp_path / "secrets.env"
    uid = _save(db, "gh runbook", f"token {FAKE_GH} for pushes")
    r = run_brain(db, "secrets", "--extract", "--dry-run", "--env-file", str(envf))
    assert "DRY RUN" in r.stdout and not envf.exists()
    assert FAKE_GH in run_brain(db, "get", uid).stdout


def test_secrets_leaves_innocent_content_alone(db, tmp_path):
    envf = tmp_path / "secrets.env"
    uid = _save(db, "plain note", "just a normal sentence about deployment steps")
    run_brain(db, "secrets", "--extract", "--env-file", str(envf), "--no-embed")
    assert "normal sentence about deployment" in run_brain(db, "get", uid).stdout


def test_secrets_matches_tokens_containing_dashes_and_underscores(db, tmp_path):
    """Regression: `secret_[A-Za-z0-9]{20,}` stopped at the first '-', so real
    tokens survived and the follow-up scan reported 'no secrets' falsely."""
    envf = tmp_path / "s.env"
    tok = "secret_plB3nYUn-_oK7GfmVHwvI5hzsm8hOu9x9e-MPPTtSw0"
    uid = _save(db, "creds note", f"Secret: {tok} for the portal")
    run_brain(db, "secrets", "--extract", "--env-file", str(envf), "--no-embed")
    got = run_brain(db, "get", uid).stdout
    assert tok not in got, "hyphenated token must be fully replaced"
    assert "${SCOUT_ORG_SECRET_1}" in got
    assert tok in envf.read_text()


def test_secrets_does_not_eat_long_ids_in_urls(db, tmp_path):
    """Regression: an unanchored `A[A-Za-z0-9_-]{40,}` matched opaque resource
    IDs inside URLs. High-entropy patterns must be context-anchored."""
    envf = tmp_path / "s.env"
    url = "https://api-prod.scoutos.com/world/Acmc5ay7sm01k00hs6rs9yvwdiZZQQmmxx11/_interact_sync"
    uid = _save(db, "api runbook", f"POST {url} to fire the agent")
    r = run_brain(db, "secrets", "--extract", "--env-file", str(envf), "--no-embed")
    assert "no secret-looking values" in r.stdout or not envf.exists()
    assert url in run_brain(db, "get", uid).stdout, "URL path id must be untouched"


def test_secrets_bearer_token_is_extracted(db, tmp_path):
    envf = tmp_path / "s.env"
    tok = "AYpQ" + "x" * 40 + "=="
    uid = _save(db, "curl runbook", f'curl -H "Authorization: Bearer {tok}" https://x.dev')
    run_brain(db, "secrets", "--extract", "--env-file", str(envf), "--no-embed")
    assert tok not in run_brain(db, "get", uid).stdout
    assert "${BEARER_TOKEN_1}" in run_brain(db, "get", uid).stdout


def test_secrets_leaves_placeholders_alone(db, tmp_path):
    """A placeholder rewritten to ${VAR} destroys the instruction."""
    envf = tmp_path / "s.env"
    uid = _save(db, "setup doc", 'export KEY="<YOUR_TOKEN_HERE_PUT_IT_HERE_NOW>"')
    run_brain(db, "secrets", "--extract", "--env-file", str(envf), "--no-embed")
    assert "YOUR_TOKEN_HERE" in run_brain(db, "get", uid).stdout


# ── v7: artifact graph ──────────────────────────────────────────────────────

def test_artifact_scan_registers_and_links(db, tmp_path):
    real = tmp_path / "report.json"
    real.write_text('{"rows": 1}')
    _save(db, "the pipeline report", f"output written to {real}")
    r = run_brain(db, "artifact", "scan")
    assert r.returncode == 0, r.stderr
    assert "1 new link" in r.stdout
    conn = sqlite3.connect(db)
    a = conn.execute("SELECT path, kind, size, sha256, missing_at FROM artifacts").fetchone()
    conn.close()
    # macOS: tmp_path is /private/var/... but the text carries the /var alias
    assert a[0].endswith("report.json") and a[1] == "file"
    assert a[2] == len('{"rows": 1}') and a[3] and a[4] is None


def test_artifact_scan_ignores_prose_slashes(db):
    _save(db, "a decision", "we chose and/or semantics, TODO/done tracking, x/y ratio")
    r = run_brain(db, "artifact", "scan")
    assert "0 reference(s)" in r.stdout or "artifacts: 0 tracked" in r.stdout


def test_artifact_check_detects_missing(db, tmp_path):
    real = tmp_path / "gone.txt"
    real.write_text("here")
    _save(db, "points at a file", f"see {real}")
    run_brain(db, "artifact", "scan")
    real.unlink()
    r = run_brain(db, "artifact", "check")
    assert "1 newly missing" in r.stdout
    assert "NEWLY MISSING" in r.stdout
    # and `get` surfaces it on the memory itself
    conn = sqlite3.connect(db)
    uid = conn.execute("SELECT uid FROM memories WHERE title='points at a file'").fetchone()[0]
    conn.close()
    assert "MISSING since" in run_brain(db, "get", uid).stdout


def test_artifact_check_detects_content_drift(db, tmp_path):
    real = tmp_path / "drift.txt"
    real.write_text("original content")
    _save(db, "cites a file", f"snapshot of {real}")
    run_brain(db, "artifact", "scan")
    real.write_text("something completely different now")
    r = run_brain(db, "artifact", "check")
    assert "1 changed" in r.stdout and "CHANGED since recorded" in r.stdout


def test_artifact_check_detects_reappearance(db, tmp_path):
    real = tmp_path / "flaky.txt"
    real.write_text("x")
    _save(db, "flaky pointer", f"file {real}")
    run_brain(db, "artifact", "scan")
    real.unlink()
    run_brain(db, "artifact", "check")
    real.write_text("x")
    r = run_brain(db, "artifact", "check")
    assert "1 reappeared" in r.stdout


def test_artifact_unchanged_file_is_not_flagged(db, tmp_path):
    real = tmp_path / "stable.txt"
    real.write_text("steady")
    _save(db, "stable pointer", f"file {real}")
    run_brain(db, "artifact", "scan")
    r = run_brain(db, "artifact", "check")
    assert "1 unchanged" in r.stdout and "0 changed" in r.stdout


def test_artifact_scan_is_idempotent(db, tmp_path):
    real = tmp_path / "once.txt"
    real.write_text("y")
    _save(db, "one pointer", f"file {real}")
    run_brain(db, "artifact", "scan")
    run_brain(db, "artifact", "scan")
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM memory_artifacts").fetchone()[0] == 1
    conn.close()


def test_artifact_list_and_dry_run(db, tmp_path):
    real = tmp_path / "listed.txt"
    real.write_text("z")
    _save(db, "listed pointer", f"file {real}")
    r = run_brain(db, "artifact", "scan", "--dry-run")
    assert "DRY RUN" in r.stdout
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 0
    conn.close()
    run_brain(db, "artifact", "scan")
    assert "listed.txt" in run_brain(db, "artifact", "list").stdout


# ── v8: LLM re-rank of the top-20 window ────────────────────────────────────

def _three(db):
    a = _save(db, "alpha topic note", "alpha alpha alpha shared token")
    b = _save(db, "beta topic note", "beta beta shared token")
    c = _save(db, "gamma topic note", "gamma shared token")
    return a, b, c


def test_rerank_reorders_by_model_verdict(db, tmp_path):
    a, b, c = _three(db)
    order = json.dumps([3, 1, 2])          # put the 3rd candidate first
    base = run_brain(db, "search", "shared token", "--json", "--no-semantic")
    base_uids = [h["uid"] for h in json.loads(base.stdout)]
    r = run_brain(db, "search", "shared token", "--json", "--no-semantic", "--rerank",
                  env_extra=_stub_claude(tmp_path, order))
    got = [h["uid"] for h in json.loads(r.stdout)]
    assert got[0] == base_uids[2], "model's first pick must lead"
    assert sorted(got) == sorted(base_uids), "reranking must not add or drop results"


def test_rerank_fails_safe_on_bad_output(db, tmp_path):
    _three(db)
    base = [h["uid"] for h in json.loads(
        run_brain(db, "search", "shared token", "--json", "--no-semantic").stdout)]
    for payload, code in [("not json", 0), ("[]", 1), ("[1,2,3]", 1)]:
        r = run_brain(db, "search", "shared token", "--json", "--no-semantic", "--rerank",
                      env_extra=_stub_claude(tmp_path, payload, exit_code=code))
        assert [h["uid"] for h in json.loads(r.stdout)] == base


def test_rerank_incomplete_permutation_keeps_every_result(db, tmp_path):
    """A model that names only some candidates must not silently drop the rest."""
    _three(db)
    base = [h["uid"] for h in json.loads(
        run_brain(db, "search", "shared token", "--json", "--no-semantic").stdout)]
    r = run_brain(db, "search", "shared token", "--json", "--no-semantic", "--rerank",
                  env_extra=_stub_claude(tmp_path, json.dumps([2])))
    got = [h["uid"] for h in json.loads(r.stdout)]
    assert sorted(got) == sorted(base)
    assert got[0] == base[1]


def test_rerank_ignores_out_of_range_indices(db, tmp_path):
    _three(db)
    base = [h["uid"] for h in json.loads(
        run_brain(db, "search", "shared token", "--json", "--no-semantic").stdout)]
    r = run_brain(db, "search", "shared token", "--json", "--no-semantic", "--rerank",
                  env_extra=_stub_claude(tmp_path, json.dumps([99, 0, -4, 2])))
    got = [h["uid"] for h in json.loads(r.stdout)]
    assert sorted(got) == sorted(base) and got[0] == base[1]


def test_no_rerank_flag_means_no_model_call(db, tmp_path):
    _three(db)
    r = run_brain(db, "search", "shared token", "--json", "--no-semantic",
                  env_extra=_stub_claude(tmp_path, "boom", exit_code=1))
    assert len(json.loads(r.stdout)) == 3


def test_rerank_respects_limit(db, tmp_path):
    _three(db)
    r = run_brain(db, "search", "shared token", "--json", "--no-semantic", "--rerank",
                  "--limit", "2", env_extra=_stub_claude(tmp_path, json.dumps([3, 1, 2])))
    assert len(json.loads(r.stdout)) == 2


# ── reachability eval harness ───────────────────────────────────────────────

def test_reachability_eval_runs_and_gates(fixture_db):
    """The harness itself must work, and its threshold must actually fail."""
    import subprocess
    import sys
    from conftest import ROOT
    db, _golden = fixture_db
    script = ROOT / "scripts" / "eval_reachability.py"
    probes = ROOT / "tests" / "fixtures" / "probes_synthetic.jsonl"
    ok = subprocess.run([sys.executable, str(script), "--db", str(db), "--probes", str(probes),
                         "--no-semantic", "--min-recall5", "0.95"],
                        capture_output=True, text=True, timeout=300)
    assert ok.returncode == 0, ok.stderr + ok.stdout
    assert "weakest entry point" in ok.stdout
    # an impossible threshold must fail, or the gate is decorative
    bad = subprocess.run([sys.executable, str(script), "--db", str(db), "--probes", str(probes),
                          "--no-semantic", "--min-recall5", "1.01"],
                         capture_output=True, text=True, timeout=300)
    assert bad.returncode == 1 and "FAIL" in bad.stderr


def test_reachability_probes_have_three_distinct_entry_points():
    """A vague probe that reuses the title's proper nouns measures nothing."""
    from conftest import ROOT
    path = ROOT / "tests" / "fixtures" / "probes_synthetic.jsonl"
    n = 0
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = json.loads(line)
        n += 1
        assert set(p["queries"]) == {"natural", "keyword", "vague"}
        qs = list(p["queries"].values())
        assert len(set(qs)) == 3, f"{p['title']}: entry points must differ"
        # the vague probe must not simply restate the title
        title_words = {w.lower().strip(".,—") for w in p["title"].split() if len(w) > 4}
        vague_words = {w.lower().strip(".,—") for w in p["queries"]["vague"].split()}
        overlap = title_words & vague_words
        assert len(overlap) <= 2, f"{p['title']}: vague probe reuses {overlap}"
    assert n >= 15


# ── implicit feedback (v8): the signal nobody has to remember to send ───────

def test_implicit_feedback_on_get_after_recall(db):
    uid = _save(db, "implicit signal memory", "surfaced then opened")
    run_brain(db, "context", "implicit signal", "--no-semantic")   # surfaces it
    run_brain(db, "get", uid)                                      # opening = useful
    conn = sqlite3.connect(db)
    n = conn.execute("SELECT COUNT(*) FROM memory_feedback WHERE note='implicit'").fetchone()[0]
    conn.close()
    assert n == 1


def test_no_implicit_feedback_without_a_prior_recall(db):
    """A direct `get` is not evidence brain surfaced anything useful."""
    uid = _save(db, "cold get memory", "never surfaced first")
    run_brain(db, "get", uid)
    conn = sqlite3.connect(db)
    n = conn.execute("SELECT COUNT(*) FROM memory_feedback").fetchone()[0]
    conn.close()
    assert n == 0


def test_implicit_feedback_capped_once_per_day(db):
    """A loop opening the same memory must not be able to inflate its rank."""
    uid = _save(db, "loopy memory", "surfaced then opened many times")
    run_brain(db, "context", "loopy", "--no-semantic")
    for _ in range(5):
        run_brain(db, "get", uid)
    conn = sqlite3.connect(db)
    n = conn.execute("SELECT COUNT(*) FROM memory_feedback WHERE note='implicit'").fetchone()[0]
    conn.close()
    assert n == 1


def test_implicit_feedback_can_be_disabled(db):
    uid = _save(db, "opted out memory", "surfaced then opened")
    run_brain(db, "context", "opted out", "--no-semantic")
    run_brain(db, "get", uid, env_extra={"BRAIN_NO_IMPLICIT_FEEDBACK": "1"})
    conn = sqlite3.connect(db)
    n = conn.execute("SELECT COUNT(*) FROM memory_feedback").fetchone()[0]
    conn.close()
    assert n == 0

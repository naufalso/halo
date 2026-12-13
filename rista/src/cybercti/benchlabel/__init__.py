"""Shared labelling kit for the benchmark test coverage scale-up (Phase 2 task K).

Step 1 (calls, ledger, votes):
- ``config``: the judges yaml, voter lookup and the refusal of banned judge model IDs.
- ``keys``: reads one API key from the project .env inside the process; redaction of key text.
- ``locking``: a lock shared by threads, processes and nodes (fcntl on a lock file, or mkdir).
- ``ledger``: one append-only JSONL per provider; reserve before a call, settle after, caps per
  provider and per track, stop files, a shared call spacing (rate limit) and concurrency.
- ``client``: OpenAI-compatible chat completions through the ledger, with retries.
- ``votes``: the resumable vote runner that writes vote rows for a track.
- ``prices``: parsers for the saved price pages.

Step 2 (majority, sheets, provisional items): ``majority``, ``sheets``, ``review``, ``items``,
``assemble``.

These outputs are benchmark test labels and judge outputs, never training data.
"""

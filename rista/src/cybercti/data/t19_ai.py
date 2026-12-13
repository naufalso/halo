"""AI-translated t19 candidates (benchmark scale-up, Phase 2 task D).

One model drafts a Sigma rule from a Splunk detection's search; ``cybercti.tasks.t19``
then runs the same item checks as for its own translations; three voters judge whether
a passing rule expresses the logic of the search. The drafter never sees log events, so
the check against the attack log is independent of the draft. A draft that fails any
check is dropped, never repaired.

These prompts and checks produce benchmark test labels only, never training data.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import yaml

from cybercti.benchlabel.votes import extract_json_object, json_parser
from cybercti.data.t19_categories import SYSMON_CHANNEL, EventCategory
from cybercti.tasks import t19

DRAFT_PROMPT_VERSION = "trackD-draft-v1"
FIDELITY_PROMPT_VERSION = "trackD-fidelity-v2"
V3_MAX_TOKENS = 32768  # pilot_rules_v2.md: DeepSeek ran out of output while reasoning at 8192
FIDELITY_QUESTION = "Does the Sigma rule express the logic of the Splunk detection? Answer yes or no."

_FIELD_NOTES = """\
Splunk data model fields and the Sysmon fields they stand for:
- Processes.process: CommandLine. Processes.parent_process: ParentCommandLine.
- Processes.process_name, process_exec: the file name part of Image (for example Image|endswith: '\\cmd.exe'). Processes.process_path: Image.
- Processes.parent_process_name, parent_process_exec: the file name part of ParentImage. Processes.parent_process_path: ParentImage.
- Processes.original_file_name: OriginalFileName. Processes.process_current_directory: CurrentDirectory. Processes.process_integrity_level: IntegrityLevel. Processes.user: User.
- Registry.registry_path: TargetObject. Registry.registry_value_name: the last part of TargetObject. Registry.registry_value_data: Details (Sysmon writes DWORD data as 'DWORD (0x00000001)').
- Registry.action: EventType (modified is SetValue, created is CreateKey, deleted is DeleteKey or DeleteValue, renamed is RenameKey).
- Filesystem.file_path: TargetFilename. Filesystem.file_name: the file name part of TargetFilename. Filesystem.action created or modified: EventID 11.
- Registry.process_name, Filesystem.process_name: the file name part of Image."""

_EXTRA_FIELD_NOTES = """\
For image load, network connection, DNS query and process access events (EventCode is EventID):
- Image load: loaded_file and loaded_file_path stand for ImageLoaded; process_name and process_path for Image.
- Network: All_Traffic dest_port is DestinationPort, dest_ip is DestinationIp, dest and dest_host are DestinationHostname or DestinationIp, src_ip is SourceIp; app and process_name stand for Image.
- DNS: query is QueryName, answer is QueryResults; process_name stands for Image.
- Process access: SourceImage, TargetImage, GrantedAccess, CallTrace."""

_MATCHER_NOTES = """\
How a rule is matched against one event:
- A plain value matches the whole field, case-insensitive, with * and ? as wildcards.
- |contains, |startswith and |endswith match literal text, case-insensitive (no wildcards inside the value).
- |re is a Python regular expression searched in the field, case-sensitive unless it starts with (?i), at most 512 characters.
- A list of values matches any of them; |all requires all of them.
- Keys of one map are joined by and; a list of maps is joined by or.
- The condition supports and, or, not, parentheses, "1 of name*" and "all of name*"."""

_RESHAPE_NOTE = (
    "Commands that only aggregate or reshape results (stats and tstats grouping, rename, convert, "
    "time conversion, drop_dm_object_name, the detection's own *_filter macro) do not change which "
    "events are detected. Filtering commands (where, search, regex, rex or eval used to filter) do."
)


_WINDOWS_FIELD_NOTES = """\
PowerShell script block and Security process creation events (EventCode is EventID):
- PowerShell 4104: ScriptBlockText is the script text, Path the script file.
- Security 4688: New_Process_Name, Processes.process_path stand for NewProcessName (a full path; process_name is its file name part). Processes.process stands for CommandLine. parent_process_path and Creator_Process_Name stand for ParentProcessName (parent_process_name is its file name part). Processes.user stands for SubjectUserName.
- A 4688 event has no OriginalFileName, parent command line, hash or integrity level field: a positive condition on one never matches."""


def _is_sysmon(extra: tuple[EventCategory, ...]) -> bool:
    """True for the frozen categories and the added Sysmon ones."""
    return all(c.channel == SYSMON_CHANNEL for c in extra)


def _field_notes(extra: tuple[EventCategory, ...]) -> str:
    if not _is_sysmon(extra):
        return _WINDOWS_FIELD_NOTES
    return f"{_FIELD_NOTES}\n{_EXTRA_FIELD_NOTES}" if extra else _FIELD_NOTES


def _categories_note(extra: tuple[EventCategory, ...] = ()) -> str:
    if not _is_sysmon(extra):
        return "\n".join(
            f"- logsource {', '.join(f'{k}: {v}' for k, v in c.logsource)} "
            f"(EventID {', '.join(map(str, c.event_ids))}): {c.prompt_fields()}"
            for c in extra
        )
    ids = {"process_creation": "1", "file_event": "11", "registry_event": "12, 13, 14"}
    lines = [f"- {c} (Sysmon EventID {e}): {t19.PROMPT_FIELDS[c]}" for c, e in ids.items()]
    lines += [f"- {c.name} (Sysmon EventID {c.event_ids[0]}): {c.prompt_fields()}" for c in extra]
    return "\n".join(lines)


def macro_definitions(search: str, macros: dict[str, t19.Macro], depth: int = 0) -> dict[str, str]:
    """Definitions of the macros a search calls, and of the macros those call."""
    out: dict[str, str] = {}
    for call in re.findall(r"`([^`]+)`", re.sub(r"```.*?```", " ", search, flags=re.DOTALL)):
        m = re.match(r"^\s*([\w-]+)(?:\((.*)\))?\s*$", call, flags=re.DOTALL)
        if not m:
            continue
        name, args = m.group(1), m.group(2)
        key = f"{name}({len(args.split(','))})" if args else name
        if key in macros and key not in out:
            out[key] = macros[key].definition.strip()
            if depth < 5:
                for k, v in macro_definitions(out[key], macros, depth + 1).items():
                    out.setdefault(k, v)
    return out


def lookup_block(search: str, lookup_dir: Path) -> str:
    """The key column of each lookup table a search reads, or "" when it reads none."""
    text = re.sub(r"```.*?```", " ", search, flags=re.DOTALL)
    names = sorted(set(re.findall(r"\b(?:input)?lookup\s+(?:\w+=\w+\s+)*([\w-]+)", text)))
    blocks = []
    for name in names:
        meta = yaml.safe_load((lookup_dir / f"{name}.yml").read_text(encoding="utf-8"))
        with open(lookup_dir / f"{name}.csv", encoding="utf-8-sig", newline="") as fh:
            rows = [r for r in csv.reader(fh) if r]
        match = ", ".join(meta.get("match_type") or []) or "exact"
        case = "case-sensitive" if meta.get("case_sensitive_match") else "case-insensitive"
        head = f"Lookup table {name} (fixed list of {rows[0][0]} values; match type {match}; {case}):"
        blocks.append("\n".join([head, *(r[0] for r in rows[1:])]))
    if not blocks:
        return ""
    note = "A filter against a fixed lookup table is the same as listing its values in the rule."
    return "\n".join([note, *blocks])


def spl_excerpt(name: str, description: str, search: str, macros: dict[str, t19.Macro],
                lookups: str = "") -> str:
    defs = macro_definitions(search, macros)
    lines = "\n".join(f"`{k}` = {v}" for k, v in sorted(defs.items())) or "(none)"
    return (
        f"SPLUNK DETECTION\nName: {name}\nDescription: {' '.join(description.split())}\n"
        f"SPL:\n{search.strip()}\nMacro definitions:\n{lines}"
        + (f"\n{lookups}" if lookups else "")
    )


# Draft --------------------------------------------------------------------------------

DRAFT_SYSTEM = (
    "You are a detection engineer. You translate one Splunk detection into one Sigma rule over single "
    "Windows Sysmon events. Translate only the logic of the SPL: add no condition, value or exclusion "
    "that it does not have, and drop none that changes which events match. Reply with a single JSON object."
)


def draft_messages(excerpt: str, extra: tuple[EventCategory, ...] = ()) -> list[dict[str, str]]:
    user = (
        f"{excerpt}\n\n"
        "Write one Sigma rule with the same detection logic.\n"
        + (
            "Use exactly one of these log source categories (product: windows) and only its fields:\n"
            if _is_sysmon(extra)
            else "Use exactly one of these log sources and only its fields:\n"
        )
        + f"{_categories_note(extra)}\n\n{_field_notes(extra)}\n\n{_MATCHER_NOTES}\n\n{_RESHAPE_NOTE}\n"
        "Use no other modifiers, no keyword lists, no timeframe and no aggregation.\n"
        "If the logic cannot be written as one rule over single events of one category (it needs counts, "
        "thresholds over several events, joins, lookups or correlation), say so instead of approximating.\n\n"
        'Output JSON: {"expressible": true or false, "reason": "<one sentence>", '
        '"rule": "<Sigma rule as YAML text with title, logsource and detection; empty if not expressible>", '
        '"evidence": [{"kind": "quote", "text": "<a short fragment copied exactly from the SPL>"}]}'
    )
    system = DRAFT_SYSTEM if _is_sysmon(extra) else DRAFT_SYSTEM.replace("Windows Sysmon events", "Windows events")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def draft_parser(content: str, request: dict) -> tuple[Any, list[dict]]:
    answer, evidence = json_parser(required=["expressible"])(content, request)
    if not isinstance(answer["expressible"], bool):
        raise ValueError("expressible must be true or false")
    if answer["expressible"] and not str(answer.get("rule") or "").strip():
        raise ValueError("expressible is true but rule is empty")
    return answer, evidence


_STRING_MODS = {"contains", "startswith", "endswith", "re"}
_CONDITION_WORDS = {"and", "or", "not", "of", "all", "them"}


class DraftRejected(ValueError):
    pass


def check_draft(rule_text: str, extra: tuple[EventCategory, ...] = ()) -> t19.Draft:
    """The draft's category and detection block, or DraftRejected with the reason.

    The checks refuse what the t19 matcher would silently read differently from Sigma
    (unknown modifiers or fields, wildcards inside literal modifiers, character classes).
    """
    try:
        if any(isinstance(tok, yaml.AliasToken) for tok in yaml.scan(rule_text)):
            raise DraftRejected("YAML aliases")
        rule = yaml.safe_load(rule_text)
    except (yaml.YAMLError, RecursionError) as exc:
        raise DraftRejected("invalid YAML") from exc
    if not isinstance(rule, dict):
        raise DraftRejected("rule is not a mapping")
    logsource, detection = rule.get("logsource"), rule.get("detection")
    offered = {c.name: (c.logsource_dict(), c.prompt_fields()) for c in extra}
    if _is_sysmon(extra):
        offered.update({n: (t19.LOGSOURCES[n], t19.PROMPT_FIELDS[n]) for n in t19.LOGSOURCES})
    if not isinstance(logsource, dict):
        raise DraftRejected("log source category not supported")
    wanted = {"product": "windows", **{str(k): str(v) for k, v in logsource.items()}}
    wanted["product"] = wanted["product"].lower()
    category = next((n for n, (source, _) in offered.items() if source == wanted), None)
    if category is None:
        raise DraftRejected("log source category not supported")
    if not isinstance(detection, dict) or not isinstance(detection.get("condition"), str):
        raise DraftRejected("no detection.condition")
    if "timeframe" in detection:
        raise DraftRejected("timeframe")
    fields = {f.strip() for f in offered[category][1].split(",")}
    selections = {k: v for k, v in detection.items() if k != "condition"}
    if not selections or not all(isinstance(k, str) for k in selections):
        raise DraftRejected("no named selections")
    for selection in selections.values():
        maps = selection if isinstance(selection, list) else [selection]
        if not maps or not all(isinstance(m, dict) and m for m in maps):
            raise DraftRejected("selection is not a field map (keyword lists are not supported)")
        for m in maps:
            for key, value in m.items():
                name, *mods = str(key).split("|")
                if name not in fields:
                    raise DraftRejected(f"field {name} not available in {category}")
                if set(mods) - _STRING_MODS - {"all"} or len(_STRING_MODS & set(mods)) > 1:
                    raise DraftRejected(f"unsupported modifiers in {key}")
                values = value if isinstance(value, list) else [value]
                if not values or not all(isinstance(v, (str, int)) and not isinstance(v, bool) for v in values):
                    raise DraftRejected(f"unsupported value in {key}")
                literal = {"contains", "startswith", "endswith"} & set(mods)
                if literal and any("*" in str(v) for v in values):
                    raise DraftRejected(f"wildcard inside a literal modifier in {key}")
                if not _STRING_MODS & set(mods) and any("[" in str(v) for v in values):
                    raise DraftRejected(f"character class in a plain value of {key}")
    for token in re.findall(r"\(|\)|[^\s()]+", detection["condition"]):
        if token in "()" or token.lower() in _CONDITION_WORDS or token.isdigit() or token in selections:
            continue
        if "*" in token and any(re.fullmatch(re.escape(token).replace(r"\*", ".*"), s) for s in selections):
            continue
        raise DraftRejected(f"condition token {token!r} is not a selection or operator")
    return t19.Draft(category=category, detection=detection)


# Fidelity -----------------------------------------------------------------------------

FIDELITY_SYSTEM = (
    "You check whether a Sigma rule expresses the same detection logic as a Splunk detection. Judge the "
    "logic only, not whether the detection is a good idea. Reply with a single JSON object."
)


def sigma_excerpt(rule_text: str) -> str:
    return f"SIGMA RULE\n{rule_text.strip()}"


def fidelity_messages(spl_part: str, sigma_part: str,
                      extra: tuple[EventCategory, ...] = ()) -> list[dict[str, str]]:
    user = (
        f"{spl_part}\n\n{sigma_part}\n\n"
        f"{_field_notes(extra)}\n\n{_MATCHER_NOTES}\n\n{_RESHAPE_NOTE}\n\n"
        f"{FIDELITY_QUESTION}\n"
        "Answer yes when, on single Windows Sysmon events of the rule's log source, the rule selects the "
        "events that the SPL filter selects. Differences that follow from the field mapping, from "
        "case-insensitive matching or from writing the same filter another way do not count.\n"
        "Answer no when a condition, value or exclusion of the SPL is missing, added or changed so that "
        "other events are selected, or when the SPL needs counting, joins, lookups or correlation that the "
        "rule does not express.\n\n"
        "Give exactly two quotes. Each quote is one whole line copied character for character: never join, "
        "reflow or shorten lines. Take one line from the SPL or the macro definitions and one from the Sigma "
        "rule, and prefer a short line.\n\n"
        'Output JSON: {"faithful": "yes" or "no", "reason": "<one or two sentences>", "evidence": ['
        '{"kind": "quote", "text": "<one whole line of the SPL or the macro definitions>"}, '
        '{"kind": "quote", "text": "<one whole line of the Sigma rule>"}]}'
    )
    if not _is_sysmon(extra):
        user = user.replace("on single Windows Sysmon events", "on single Windows events")
    return [{"role": "system", "content": FIDELITY_SYSTEM}, {"role": "user", "content": user}]


def fidelity_parser(content: str, request: dict) -> tuple[Any, list[dict]]:
    obj = extract_json_object(content)
    if str(obj.get("faithful", "")).strip().lower() not in ("yes", "no"):
        raise ValueError('faithful must be "yes" or "no"')
    answer, evidence = json_parser(required=["faithful"])(content, request)
    answer["faithful"] = str(answer["faithful"]).strip().lower()
    return answer, evidence


def fidelity_label(answer: dict) -> str:
    return str(answer["faithful"]).lower()


def normalise_quote(text: str) -> str:
    """Whitespace, case and curly quotes folded; runs of backslashes folded to one."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\\+", r"\\", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


MIN_QUOTE_CHARS = 8


def _found(quote: str, part: str) -> bool:
    q = normalise_quote(quote)
    return len(q) >= MIN_QUOTE_CHARS and q in normalise_quote(part)


MIN_SHORT_LINE_ALNUM = 3


def _short_whole_line(quote: str, part: str) -> bool:
    """A quote under the length floor that is exactly a whole line (outer whitespace aside)."""
    q = quote.strip()
    return (
        len(normalise_quote(q)) < MIN_QUOTE_CHARS
        and sum(c.isalnum() for c in q) >= MIN_SHORT_LINE_ALNUM
        and q in {line.strip() for line in part.splitlines()}
    )


def fidelity_evidence_ok(request: dict, answer: Any, evidence: list[dict]) -> bool:
    """At least one quote found in the SPL part and at least one in the Sigma part."""
    quotes = [e.get("text") or "" for e in evidence if e.get("kind") == "quote"]

    def found_in(part: str) -> bool:
        return any(_found(q, part) or _short_whole_line(q, part) for q in quotes)

    return found_in(request["spl_part"]) and found_in(request["sigma_part"])


def draft_evidence_ok(request: dict, answer: Any, evidence: list[dict]) -> bool:
    return any(_found(e.get("text") or "", request["source_excerpt"]) for e in evidence)


# Human decisions ----------------------------------------------------------------------


def human_outcome(decision: dict, label_source: str) -> str:
    """'accept' or 'reject' for one row of the importer's decisions.jsonl.

    AI-translated items are judged for fidelity: a corrected or blind label of yes puts the
    item in the test file, no takes it out. A plain accept confirms the AI majority, which
    the caller passes in ``decision["majority_label"]``. Source items take accept or reject.
    """
    kind = decision["decision"]
    if label_source == "source_original":
        if kind in ("accept", "reject"):
            return kind
        raise ValueError(f"{decision['item_id']}: a source item takes accept or reject, not {kind}")
    if kind == "reject":
        return "reject"
    label = decision.get("corrected_label") if kind == "correct" else decision.get("majority_label")
    label = str(label or "").strip().lower()
    if label not in ("yes", "no"):
        raise ValueError(f"{decision['item_id']}: fidelity label must be yes or no, got {label!r}")
    return "accept" if label == "yes" else "reject"

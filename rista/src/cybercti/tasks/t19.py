"""Deterministic generator for t19 (Sigma rule writing), scored by rule execution.

Sources (both Apache-2.0):

* splunk/security_content: production endpoint detections whose search is a plain
  boolean filter on the Endpoint.Processes, Endpoint.Registry or Endpoint.Filesystem
  data model, and whose ``tests`` link to a splunk/attack_data Sysmon log.
* splunk/attack_data: those Sysmon logs (Git LFS objects, downloaded by
  ``scripts/fetch_attack_data_logs.py``) and the logs of other datasets as normal
  activity.

Per detection, the detection's filter is translated into a Sigma rule (the gold
answer). ``attack_events`` are the events of the detection's test logs that the
gold rule matches; ``normal_events`` are events of the same Sigma category from logs
of other parent techniques that the gold rule does not match. The prompt gives the
technique, the Sigma log source and the detection name as a behaviour hint, with
technique IDs and names removed. SigmaHQ is never read.

Split key: the detection ``id`` (UUID); date: the detection ``creation_date``. t08
uses the same key and date, so all items built from one detection share a split.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path
from typing import Any

import yaml

from cybercti.catalogs.attack import parent_technique_id
from cybercti.data.attack_data import (
    SOURCE_NAME as ATTACK_DATA_SOURCE,
)
from cybercti.data.attack_data import (
    load_dataset_refs,
    SYSMON_CHANNEL,
    load_sysmon_events,
)
from cybercti.data.config import GenContext
from cybercti.data.t19_categories import (
    MIN_NORMAL_EVENTS,
    EventCategory,
    load_category_events,
)
from cybercti.schema import ChatMessage, Item, ItemMeta, canonical_answer_json
from cybercti.scoring import score

GENERATOR_VERSION = "0.1.1"
TASK_ID = "t19"
DETECTIONS_SOURCE = "splunk_security_content"
LICENSE = "Apache-2.0"

MAX_ATTACK_EVENTS = 200
MAX_NORMAL_EVENTS = 500
# Normal candidates checked against the gold rule per item (hard negatives first).
NORMAL_CANDIDATES = 1500
HARD_NEGATIVE_SHARE = 0.4
# A gold rule that fires on more than this share of the normal candidates cannot
# separate the attack from normal activity, so its item is dropped.
MAX_GOLD_NORMAL_HIT_SHARE = 0.10
# Bytes a log file must hold to be read as Sysmon when its descriptor says otherwise.
SYSMON_MARKER = b"Microsoft-Windows-Sysmon/Operational"

SYSTEM_PROMPT = (
    "You are a detection engineer. Write one Sigma rule that detects the described "
    "behaviour in the given Windows log source and stays quiet on normal activity. "
    "The rule is run on real events: Sysmon field names, Sigma value modifiers "
    "(contains, startswith, endswith, re, all) and a detection condition are "
    "supported. Reply with a single JSON object."
)

# Sigma log source per Splunk data model, and the event fields the prompt lists.
LOGSOURCES: dict[str, dict[str, str]] = {
    "process_creation": {"product": "windows", "category": "process_creation"},
    "registry_event": {"product": "windows", "category": "registry_event"},
    "registry_set": {"product": "windows", "category": "registry_set"},
    "file_event": {"product": "windows", "category": "file_event"},
}
PROMPT_FIELDS: dict[str, str] = {
    "process_creation": (
        "EventID, Image, CommandLine, ParentImage, ParentCommandLine, OriginalFileName, "
        "CurrentDirectory, User, IntegrityLevel, Description, Product, Company"
    ),
    "registry_event": "EventID, EventType, Image, TargetObject, Details, NewName, User",
    "registry_set": "EventID, EventType, Image, TargetObject, Details, User",
    "file_event": "EventID, Image, TargetFilename, User",
}
_DATAMODEL_CATEGORY = {
    "Processes": "process_creation",
    "Registry": "registry_event",
    "Filesystem": "file_event",
}


# SPL to Sigma ------------------------------------------------------------------------


class UnsupportedSearch(ValueError):
    """The detection's search is not a plain boolean filter we can translate."""


# (Sigma field, value transform). "basename" turns a file name into a path suffix.
_FIELD_MAP: dict[str, tuple[str, str]] = {
    "Processes.process": ("CommandLine", "plain"),
    "Processes.process_name": ("Image", "basename"),
    "Processes.process_exec": ("Image", "basename"),
    "Processes.process_path": ("Image", "plain"),
    "Processes.original_file_name": ("OriginalFileName", "plain"),
    "Processes.parent_process": ("ParentCommandLine", "plain"),
    "Processes.parent_process_name": ("ParentImage", "basename"),
    "Processes.parent_process_exec": ("ParentImage", "basename"),
    "Processes.parent_process_path": ("ParentImage", "plain"),
    "Processes.process_current_directory": ("CurrentDirectory", "plain"),
    "Processes.process_integrity_level": ("IntegrityLevel", "plain"),
    "Processes.user": ("User", "plain"),
    "Registry.registry_path": ("TargetObject", "plain"),
    "Registry.registry_value_name": ("TargetObject", "basename"),
    "Registry.registry_value_data": ("Details", "regdata"),
    "Registry.action": ("EventType", "regaction"),
    "Registry.process_name": ("Image", "basename"),
    "Registry.process_path": ("Image", "plain"),
    "Registry.user": ("User", "plain"),
    "Filesystem.file_name": ("TargetFilename", "basename"),
    "Filesystem.file_path": ("TargetFilename", "plain"),
    "Filesystem.action": ("EventID", "fileaction"),
    "Filesystem.process_name": ("Image", "basename"),
    "Filesystem.process_path": ("Image", "plain"),
    "Filesystem.user": ("User", "plain"),
}
_REG_ACTIONS = {
    "modified": ["SetValue"],
    "created": ["CreateKey"],
    "deleted": ["DeleteKey", "DeleteValue"],
    "renamed": ["RenameKey"],
}
_FILE_ACTIONS = {"created": ["11"], "modified": ["11"]}

_TOKEN_RE = re.compile(
    r"""\s*(?:
        (?P<macro>`[^`]+`)
      | (?P<string>"(?:[^"\\]|\\.)*")
      | (?P<op>!=|=|\(|\)|,)
      | (?P<word>[^\s=!(),"`]+)
    )""",
    re.VERBOSE,
)


def _unescape_spl(text: str) -> str:
    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] in '\\"':
            out.append(text[i + 1])
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            if text[pos:].strip() == "":
                break
            raise UnsupportedSearch(f"cannot tokenize at {text[pos : pos + 30]!r}")
        kind = m.lastgroup or ""
        value = m.group(kind)
        if kind == "string":
            value = _unescape_spl(value[1:-1])
        tokens.append((kind, value))
        pos = m.end()
    return tokens


@dataclass(frozen=True)
class Macro:
    args: tuple[str, ...]
    definition: str


def load_macros(macro_dir: Path) -> dict[str, Macro]:
    macros: dict[str, Macro] = {}
    for path in sorted(macro_dir.glob("*.yml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        name = str(data.get("name") or path.stem)
        args = tuple(str(a) for a in (data.get("arguments") or []))
        key = f"{name}({len(args)})" if args else name
        macros[key] = Macro(args=args, definition=str(data.get("definition") or ""))
    return macros


_MACRO_CALL_RE = re.compile(r"^([\w-]+)(?:\((.*)\))?$", re.DOTALL)


def _expand_macro(
    token: str, macros: dict[str, Macro], depth: int
) -> list[tuple[str, str]]:
    if depth > 10:
        raise UnsupportedSearch("macro recursion too deep")
    m = _MACRO_CALL_RE.match(token.strip("`").strip())
    if not m:
        raise UnsupportedSearch(f"bad macro {token}")
    name, arg_text = m.group(1), m.group(2)
    args = [a.strip().strip('"') for a in arg_text.split(",")] if arg_text else []
    key = f"{name}({len(args)})" if args else name
    if key not in macros:
        raise UnsupportedSearch(f"unknown macro {key}")
    macro = macros[key]
    definition = macro.definition
    for arg_name, arg_value in zip(macro.args, args, strict=True):
        definition = definition.replace(f"${arg_name}$", arg_value)
    if "|" in definition:
        raise UnsupportedSearch(f"macro {name} is not a filter")
    return _expand_tokens(_tokenize(definition), macros, depth + 1)


def _expand_tokens(
    tokens: list[tuple[str, str]], macros: dict[str, Macro], depth: int = 0
) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for kind, value in tokens:
        if kind == "macro":
            out.append(("op", "("))
            out.extend(_expand_macro(value, macros, depth))
            out.append(("op", ")"))
        else:
            out.append((kind, value))
    return out


# AST: ("and", [..]) | ("or", [..]) | ("not", node) | ("match", field, mode, (values,))
Node = tuple[Any, ...]


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> tuple[str, str]:
        if self.pos >= len(self.tokens):
            raise UnsupportedSearch("unexpected end of search")
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> Node:
        node = self.parse_and()
        if self.pos != len(self.tokens):
            raise UnsupportedSearch(
                f"trailing tokens {self.tokens[self.pos : self.pos + 3]}"
            )
        return node

    # SPL precedence: NOT binds tightest, then OR, then AND (explicit or implied by
    # juxtaposition), so "A AND B OR C" means A AND (B OR C).
    def parse_and(self) -> Node:
        parts = [self.parse_or()]
        while True:
            tok = self.peek()
            if tok is None or tok == ("op", ")"):
                break
            if tok == ("word", "AND"):
                self.take()
            parts.append(self.parse_or())
        return parts[0] if len(parts) == 1 else ("and", parts)

    def parse_or(self) -> Node:
        parts = [self.parse_not()]
        while self.peek() == ("word", "OR"):
            self.take()
            parts.append(self.parse_not())
        return parts[0] if len(parts) == 1 else ("or", parts)

    def parse_not(self) -> Node:
        if self.peek() == ("word", "NOT"):
            self.take()
            return ("not", self.parse_not())
        return self.parse_primary()

    def parse_primary(self) -> Node:
        tok = self.peek()
        if tok is None:
            raise UnsupportedSearch("unexpected end of search")
        if tok == ("op", "("):
            self.take()
            node = self.parse_and()
            if self.peek() != ("op", ")"):
                raise UnsupportedSearch("unclosed parenthesis")
            self.take()
            return node
        kind, name = self.take()
        if kind == "string" and re.fullmatch(r"[A-Za-z]+\.[a-z_]+", name):
            kind = "word"  # quoted field name, e.g. "Processes.process_name"="x"
        if kind != "word":
            raise UnsupportedSearch(f"expected a field, got {tok}")
        nxt = self.peek()
        if nxt in (("op", "="), ("op", "!=")):
            op = self.take()[1]
            vkind, value = self.take()
            if vkind not in ("word", "string"):
                raise UnsupportedSearch(f"bad value for {name}")
            node = _atom(name, [value])
            return ("not", node) if op == "!=" else node
        if nxt is not None and nxt[0] == "word" and nxt[1].upper() == "IN":
            self.take()
            if self.take() != ("op", "("):
                raise UnsupportedSearch("IN without (")
            values: list[str] = []
            while True:
                vkind, value = self.take()
                if vkind not in ("word", "string"):
                    raise UnsupportedSearch(f"bad IN value for {name}")
                values.append(value)
                sep = self.take()
                if sep == ("op", ",") and self.peek() == ("op", ")"):
                    sep = self.take()  # trailing comma
                if sep == ("op", ")"):
                    break
                if sep != ("op", ","):
                    raise UnsupportedSearch("bad IN list")
            return _atom(name, values)
        raise UnsupportedSearch(f"bare term {name!r}")


def _atom(spl_field: str, values: list[str]) -> Node:
    if spl_field not in _FIELD_MAP:
        raise UnsupportedSearch(f"unsupported field {spl_field}")
    sigma_field, mode = _FIELD_MAP[spl_field]
    patterns: list[str] = []
    for raw in values:
        if mode == "basename":
            v = raw if raw.startswith("*") else "*\\" + raw
            patterns.append(v)
        elif mode == "regaction":
            if raw.lower() not in _REG_ACTIONS:
                raise UnsupportedSearch(f"registry action {raw}")
            patterns.extend(_REG_ACTIONS[raw.lower()])
        elif mode == "fileaction":
            if raw.lower() not in _FILE_ACTIONS:
                raise UnsupportedSearch(f"file action {raw}")
            patterns.extend(_FILE_ACTIONS[raw.lower()])
        elif mode == "regdata":
            # Sysmon writes DWORD data as "DWORD (0x00000001)"; Splunk's add-on
            # extracts "0x00000001".
            if re.fullmatch(r"0x[0-9a-fA-F]{8}", raw):
                patterns.append(f"DWORD ({raw.lower()})")
            else:
                patterns.append(raw)
        else:
            patterns.append(raw)
    return ("match", sigma_field, tuple(dict.fromkeys(patterns)))


def _simplify(node: Node) -> Node:
    kind = node[0]
    if kind == "match":
        return node
    if kind == "not":
        inner = _simplify(node[1])
        return inner[1] if inner[0] == "not" else ("not", inner)
    parts: list[Node] = []
    for part in node[1]:
        part = _simplify(part)
        if part[0] == kind:
            parts.extend(part[1])
        else:
            parts.append(part)
    if kind == "or":
        # Merge alternatives on the same field into one value list.
        merged: list[Node] = []
        by_field: dict[str, int] = {}
        for part in parts:
            if part[0] == "match" and part[1] in by_field:
                idx = by_field[part[1]]
                old = merged[idx]
                merged[idx] = ("match", old[1], tuple(dict.fromkeys(old[2] + part[2])))
            else:
                if part[0] == "match":
                    by_field[part[1]] = len(merged)
                merged.append(part)
        parts = merged
    return parts[0] if len(parts) == 1 else (kind, parts)


def _value_key(pattern: str) -> tuple[str | None, str]:
    """SPL wildcard pattern -> (Sigma modifier, value)."""
    if pattern == "*":
        return None, "*"
    inner = pattern.strip("*")
    lead, trail = pattern.startswith("*"), pattern.endswith("*")
    if "*" not in inner and inner:
        if lead and trail:
            return "contains", inner
        if lead:
            return "endswith", inner
        if trail:
            return "startswith", inner
        if "?" not in inner and "[" not in inner:
            return None, inner
    # Inner wildcards (or fnmatch metacharacters, which SPL treats as literals):
    # an anchored, case-insensitive regex keeps SPL's meaning exactly.
    body = ".*".join(re.escape(piece) for piece in pattern.split("*"))
    return "re", f"(?i)^{body}$"


def _match_selection(node: Node) -> dict[str, Any] | list[dict[str, Any]]:
    _, sigma_field, patterns = node
    groups: dict[str | None, list[str]] = {}
    for pat in patterns:
        mod, value = _value_key(pat)
        groups.setdefault(mod, []).append(value)
    maps = []
    for mod in sorted(groups, key=lambda m: (m is not None, m or "")):
        key = sigma_field if mod is None else f"{sigma_field}|{mod}"
        vals = groups[mod]
        maps.append({key: vals[0] if len(vals) == 1 else vals})
    return maps[0] if len(maps) == 1 else maps


class _Emitter:
    def __init__(self) -> None:
        self.detection: dict[str, Any] = {}
        self.counts = {"selection": 0, "filter": 0}

    def name(self, prefix: str) -> str:
        self.counts[prefix] += 1
        return f"{prefix}_{self.counts[prefix]}"

    def emit(self, node: Node, negated: bool = False) -> str:
        prefix = "filter" if negated else "selection"
        kind = node[0]
        if kind == "match":
            name = self.name(prefix)
            self.detection[name] = _match_selection(node)
            return name
        if kind == "not":
            return f"not {self.emit(node[1], not negated)}"
        parts = node[1]
        if kind == "and":
            # Positive single-map matches on distinct fields share one selection.
            plain: list[dict[str, Any]] = []
            rest: list[Node] = []
            seen_fields: set[str] = set()
            for part in parts:
                sel = _match_selection(part) if part[0] == "match" else None
                if isinstance(sel, dict) and part[1] not in seen_fields:
                    plain.append(sel)
                    seen_fields.add(part[1])
                else:
                    rest.append(part)
            terms = []
            if plain:
                name = self.name(prefix)
                merged: dict[str, Any] = {}
                for sel in plain:
                    merged.update(sel)
                self.detection[name] = merged
                terms.append(name)
            terms.extend(self.emit(p, negated) for p in rest)
            return terms[0] if len(terms) == 1 else "(" + " and ".join(terms) + ")"
        terms = [self.emit(p, negated) for p in parts]
        return "(" + " or ".join(terms) + ")"


def spl_where_clause(search: str) -> tuple[str, str]:
    """Return (data model, WHERE text) of a tstats data model search."""
    m = re.search(
        r"datamodel\s*=\s*Endpoint\.(Processes|Registry|Filesystem)\b", search
    )
    if not m:
        raise UnsupportedSearch("not an Endpoint data model search")
    head = search[: m.start()]
    if head.count("|") != 1 or "tstats" not in head:
        raise UnsupportedSearch("data model search is not the first command")
    rest = re.sub(r"```.*?```", " ", search[m.end() :], flags=re.DOTALL)  # SPL comments
    masked = _mask_strings(rest)
    first_pipe = re.search(r"\|", masked)
    clause = rest[: first_pipe.start()] if first_pipe else rest
    tail = masked[first_pipe.start() :] if first_pipe else ""
    # Commands after the data model search may only reshape the results; anything that
    # filters or enriches them (where, search, lookup, stats, eval) is not translated.
    for cmd in re.findall(r"\|\s*`?([\w-]+)", tail):
        if cmd not in (
            "drop_dm_object_name",
            "security_content_ctime",
            "rename",
            "fields",
            "table",
            "sort",
            "dedup",
            "fillnull",
        ) and not cmd.endswith("_filter"):
            raise UnsupportedSearch(f"post-processing command {cmd}")
    w = re.match(r"\s*where\s", clause, flags=re.IGNORECASE)
    if not w:
        raise UnsupportedSearch("no WHERE clause")
    body = clause[w.end() :]
    by = re.search(r"\sby\s", _mask_strings(body), flags=re.IGNORECASE)
    if by:
        body = body[: by.start()]
    return m.group(1), body.strip()


def _mask_strings(text: str) -> str:
    return re.sub(r'"(?:[^"\\]|\\.)*"', lambda m: "x" * len(m.group(0)), text)


def translate_search(search: str, macros: dict[str, Macro]) -> tuple[str, Node]:
    """Return (Sigma category, simplified AST) for a detection search."""
    model, where = spl_where_clause(search)
    tokens = _expand_tokens(_tokenize(where), macros)
    for kind, value in tokens:
        if kind == "word" and value.endswith(".") is False and "." in value:
            prefix = value.split(".", 1)[0]
            if prefix in _DATAMODEL_CATEGORY and prefix != model:
                raise UnsupportedSearch(f"field {value} outside {model}")
    ast = _simplify(_Parser(tokens).parse())
    if not _has_positive(ast):
        raise UnsupportedSearch("filter has no positive term")
    return _DATAMODEL_CATEGORY[model], ast


def _has_positive(node: Node) -> bool:
    if node[0] == "match":
        return True
    if node[0] == "not":
        return False
    return any(_has_positive(p) for p in node[1])


def build_rule_yaml(
    *,
    title: str,
    description: str,
    techniques: list[str],
    logsource: dict[str, str],
    ast: Node,
    author: str,
    reference: str,
) -> str:
    emitter = _Emitter()
    condition = emitter.emit(ast)
    if (
        condition.startswith("(")
        and condition.endswith(")")
        and _balanced(condition[1:-1])
    ):
        condition = condition[1:-1]
    return rule_yaml_from_detection(
        title=title,
        description=description,
        techniques=techniques,
        logsource=logsource,
        detection={**emitter.detection, "condition": condition},
        author=author,
        reference=reference,
    )


def rule_yaml_from_detection(
    *,
    title: str,
    description: str,
    techniques: list[str],
    logsource: dict[str, str],
    detection: dict[str, Any],
    author: str,
    reference: str,
) -> str:
    """The gold rule text: fixed metadata around one Sigma detection block."""
    rule = {
        "title": title,
        "status": "experimental",
        "description": description,
        "references": [reference],
        "author": author,
        "tags": [f"attack.{t.lower()}" for t in techniques],
        "logsource": dict(logsource),
        "detection": detection,
        "level": "medium",
    }
    return yaml.safe_dump(rule, sort_keys=False, allow_unicode=True, width=1000)


def _balanced(text: str) -> bool:
    depth = 0
    for ch in text:
        depth += ch == "("
        depth -= ch == ")"
        if depth < 0:
            return False
    return depth == 0


# Rule execution (same matcher as the t19 scorer) -------------------------------------


def compile_rule(rule_yaml: str):
    """Return a predicate event -> bool using the scorer's Sigma matcher."""
    from cybercti.scoring.scorers import _eval_sigma_condition

    rule = yaml.safe_load(rule_yaml)
    detection = rule["detection"]
    condition = detection["condition"]
    selections = {
        str(k): v for k, v in detection.items() if k not in ("condition", "timeframe")
    }

    def matches(event: dict[str, Any]) -> bool:
        return bool(_eval_sigma_condition(condition, selections, event, None))

    return matches


# Detections ---------------------------------------------------------------------------


@dataclass
class Detection:
    path: str  # repo-relative
    id: str
    name: str
    description: str
    creation_date: str | None
    techniques: list[str]
    author: str
    search: str
    sysmon_logs: list[str] = field(default_factory=list)
    other_logs: list[str] = field(default_factory=list)  # test logs declared with another source


_MEDIA_RE = re.compile(
    r"^https?://media\.githubusercontent\.com/media/splunk/attack_data/[^/]+/"
)


def load_detections(repo: Path) -> list[Detection]:
    out = []
    for path in sorted((repo / "detections" / "endpoint").glob("*.yml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if data.get("status") != "production":
            continue
        logs, other = [], []
        for test in data.get("tests") or []:
            for ref in test.get("attack_data") or []:
                src = str(ref.get("source", "")).lower()
                ref_path = _MEDIA_RE.sub("", str(ref.get("data", ""))).lstrip("/")
                if "microsoft-windows-sysmon/operational" in src:
                    logs.append(ref_path)
                elif src != "not_applicable":
                    other.append(ref_path)
        created = data.get("creation_date")
        out.append(
            Detection(
                path=path.relative_to(repo).as_posix(),
                id=str(data.get("id") or ""),
                name=str(data.get("name") or "").strip(),
                description=str(data.get("description") or "").strip(),
                creation_date=str(created)[:10] if created else None,
                techniques=sorted(
                    {
                        str(t).strip().upper()
                        for t in (data.get("mitre_attack_id") or [])
                    }
                ),
                author=str(data.get("author") or "").strip(),
                search=str(data.get("search") or ""),
                sysmon_logs=sorted(set(logs)),
                other_logs=sorted(set(other) - set(logs)),
            )
        )
    return out


# Prompt -------------------------------------------------------------------------------

_TECH_ID_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b", re.IGNORECASE)


def behaviour_hint(name: str) -> str:
    """Detection name without technique IDs.

    Technique names stay: the technique is part of t19's input (it is on the prompt's
    "Technique:" line), and many technique names are tool names the hint needs, such
    as Mshta or Regsvr32.
    """
    text = _TECH_ID_RE.sub(" ", name)
    return re.sub(r"\s+", " ", text).strip(" -:,")


def _first_sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    m = re.match(r"(.+?\.)(\s|$)", text)
    return m.group(1) if m else text


def build_prompt(
    technique_id: str,
    technique_name: str,
    logsource: dict[str, str],
    category: str,
    hint: str,
    fields: str | None = None,
    system: str = SYSTEM_PROMPT,
) -> list[ChatMessage]:
    ls = ", ".join(f"{k}: {v}" for k, v in logsource.items())
    user = (
        f"Technique: {technique_id} ({technique_name})\n"
        f"Log source: {ls}\n"
        f"Behaviour to detect: {hint}\n"
        f"Event fields available: {fields or PROMPT_FIELDS[category]}\n\n"
        "Write a Sigma rule for this behaviour. Use exactly this log source, tag the rule "
        f"with attack.{technique_id.lower()}, and keep the detection specific enough to "
        "avoid matching normal activity.\n"
        'Output JSON format: {"rule": "<Sigma rule as YAML text>"}'
    )
    return [
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content=user),
    ]


# Event pool ---------------------------------------------------------------------------


def _event_key(event: dict[str, Any]) -> str:
    return repr(sorted(event.items()))


def _item_category(category: str, attack: list[dict[str, Any]]) -> str:
    if (
        category == "registry_event"
        and attack
        and all(e["EventID"] == 13 for e in attack)
    ):
        return "registry_set"
    return category


def _category_filter(category: str):
    if category == "registry_set":
        return lambda e: e["EventID"] == 13
    if category == "registry_event":
        return lambda e: e["EventID"] in (12, 13, 14)
    if category == "file_event":
        return lambda e: e["EventID"] == 11
    return lambda e: e["EventID"] == 1


def _hard_key(category: str, event: dict[str, Any]) -> str:
    if category == "process_creation":
        return str(event.get("Image", "")).lower().rsplit("\\", 1)[-1]
    if category.startswith("registry"):
        parts = str(event.get("TargetObject", "")).lower().split("\\")
        return "\\".join(parts[:4])
    return str(event.get("TargetFilename", "")).lower().rsplit(".", 1)[-1]


def _has_event_id(event_ids: tuple[int, ...], event: dict[str, Any]) -> bool:
    return event["EventID"] in event_ids


def _file_name(value: Any) -> str:
    return str(value or "").lower().rsplit("\\", 1)[-1]


def _rng(ctx: GenContext, key: str) -> random.Random:
    digest = hashlib.sha256(f"{ctx.seed}:{TASK_ID}:{key}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


# Generator ----------------------------------------------------------------------------


@dataclass
class DropLog:
    reasons: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    examples: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    by_detection: dict[str, str] = field(default_factory=dict)  # detection path -> reason

    def add(self, reason: str, what: str) -> None:
        self.reasons[reason] += 1
        self.by_detection[what.split(": ")[0]] = reason
        if len(self.examples[reason]) < 5:
            self.examples[reason].append(what)


LAST_DROPS = DropLog()


@dataclass(frozen=True)
class Draft:
    """A detection block written outside the SPL translator for one detection."""

    category: str  # a key of LOGSOURCES
    detection: dict[str, Any]  # selections and "condition"


def _holds_sysmon(path: Path) -> bool:
    return SYSMON_MARKER in path.read_bytes() and bool(load_sysmon_events(path))


def generate(
    ctx: GenContext,
    *,
    content_channel: bool = False,
    extra_log_roots: Sequence[Path] = (),
    drafts: Mapping[str, Draft] | None = None,
    only_ids: Collection[str] | None = None,
    any_declared_source: bool = False,
    extra_categories: Sequence[EventCategory] = (),
    min_normal: int = MIN_NORMAL_EVENTS,
) -> list[Item]:
    """Build the t19 items. The keyword arguments are for later benchmark versions; with
    their defaults the output is the frozen Stage 3 build.

    content_channel: a detection's own Sysmon test log is also used when the attack_data
        descriptor labels the file with another channel but it holds Sysmon events.
    extra_log_roots: more folders (laid out like the log root) for a detection's own test
        logs, read only when content_channel is set.
    drafts: build only these detections, with the given detection block as the gold rule
        in place of the SPL translation. Every item check stays the same.
    only_ids: build only these detections.
    any_declared_source: also use a detection's test logs that it declares with another
        source (XmlWinEventLog:Security and so on), for the Sysmon events they hold. Needs
        content_channel.
    extra_categories: more event categories (``cybercti.data.t19_categories``) for drafted
        rules. Their normal pool keeps one event per distinct behaviour, and an item with
        fewer than ``min_normal`` normal events is dropped.

    None of these arguments changes the events, prompts or normal pools of the frozen
    categories.
    """
    if any_declared_source and not content_channel:
        raise ValueError("any_declared_source needs content_channel")
    sc_repo = ctx.source_dir(DETECTIONS_SOURCE) / "repo"
    ad_root = ctx.source_dir(ATTACK_DATA_SOURCE)
    ad_repo = ad_root / "repo"
    log_root = ad_root / "logs"
    attack = ctx.catalogs.attack
    if attack is None:
        raise FileNotFoundError(f"ATT&CK catalog missing under {ctx.catalog_dir}")
    macros = load_macros(sc_repo / "macros")
    detections = load_detections(sc_repo)
    refs = {r.path: r for r in load_dataset_refs(ad_repo)}
    drops = DropLog()
    LAST_DROPS.reasons.clear()
    LAST_DROPS.examples.clear()
    LAST_DROPS.by_detection.clear()
    roots = [log_root, *map(Path, extra_log_roots)] if content_channel else [log_root]

    def file_of(path: str) -> Path | None:
        return next((r / path for r in roots if (r / path).is_file()), None)

    extras = {c.name: c for c in extra_categories}
    extra_by_id = {i: c for c in extra_categories for i in c.event_ids}
    logsources = {**LOGSOURCES, **{n: c.logsource_dict() for n, c in extras.items()}}

    @cache
    def events_of(path: str) -> tuple[dict[str, Any], ...]:
        file = file_of(path) or log_root / path
        return tuple(load_sysmon_events(file) + load_category_events(file, tuple(extra_categories)))

    def usable(path: Path) -> bool:
        return _holds_sysmon(path) or bool(load_category_events(path, tuple(extra_categories)))

    available = {
        p for p, r in refs.items() if (log_root / p).is_file() and "sysmon" in r.channel
    }

    # Normal pool per category: distinct events with the logs they came from.
    pool: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    pool_logs: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    # Extra categories: per distinct behaviour, one event from each log that has it.
    behaviours: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for path in sorted(available):
        for ev in events_of(path):
            extra = extra_by_id.get(ev["EventID"])
            if extra is not None:
                behaviours[extra.name][extra.behaviour_key(ev)].setdefault(path, ev)
                continue
            cat = _cat_of(ev)
            key = _event_key(ev)
            pool[cat].setdefault(key, ev)
            pool_logs[cat][key].add(path)
    pool_keys = {cat: sorted(keys) for cat, keys in pool.items()}
    # Categories of another channel: their pool also comes from the logs of that channel.
    channels = {c.channel for c in extra_categories} - {SYSMON_CHANNEL}
    channel_logs = {p for p, r in refs.items() if r.channel.lower() in channels and file_of(p) is not None}
    for path in sorted(channel_logs - available):
        for ev in load_category_events(file_of(path) or log_root / path, tuple(extra_categories)):
            extra = extra_by_id[ev["EventID"]]
            if extra.channel != SYSMON_CHANNEL:
                behaviours[extra.name][extra.behaviour_key(ev)].setdefault(path, ev)

    items: list[Item] = []
    for det in detections:
        what = det.path
        if only_ids is not None and det.id not in only_ids:
            continue
        if drafts is not None and det.id not in drafts:
            continue
        declared = det.sysmon_logs
        if any_declared_source:
            declared = sorted({*det.sysmon_logs, *det.other_logs})
        if not declared:
            continue
        if not det.id or not det.creation_date:
            drops.add("no id or creation_date", what)
            continue
        draft = drafts[det.id] if drafts is not None else None
        if draft is None:
            try:
                category, ast = translate_search(det.search, macros)
            except UnsupportedSearch as exc:
                drops.add("search not translatable", f"{what}: {exc}")
                continue
        else:
            category, ast = draft.category, None
        logs = [p for p in det.sysmon_logs if p in available]
        if content_channel:
            logs = [
                p
                for p in declared
                if p in available
                or (p in refs and (f := file_of(p)) is not None and usable(f))
            ]
        if not logs:
            drops.add("test log not downloaded", what)
            continue
        techs = [t for t in det.techniques if t in attack.techniques]
        if not techs:
            drops.add("no ATT&CK technique in catalog", what)
            continue
        log_techs = {t for p in logs for t in refs[p].techniques}
        technique = next((t for t in techs if t in log_techs), techs[0])
        tech_name = attack.techniques[technique].name
        split = ctx.split_for(det.id, det.creation_date)

        probe_ls = logsources[category]
        extra = extras.get(category)
        metadata: dict[str, Any] = {
            "title": det.name,
            "description": _first_sentence(det.description),
            "techniques": techs,
            "logsource": probe_ls,
            "author": det.author,
            "reference": f"https://github.com/splunk/security_content/blob/develop/{det.path}",
        }
        if draft is None:
            rule = build_rule_yaml(ast=ast, **metadata)
        else:
            rule = rule_yaml_from_detection(detection=draft.detection, **metadata)
        matches = compile_rule(rule)
        if extra is None:
            cat_ok = _category_filter(category)
        else:
            cat_ok = partial(_has_event_id, extra.event_ids)
        seen: dict[str, dict[str, Any]] = {}
        total_cat = 0
        for p in logs:
            for ev in events_of(p):
                if not cat_ok(ev):
                    continue
                total_cat += 1
                if matches(ev):
                    seen.setdefault(_event_key(ev), ev)
        if not seen:
            drops.add("gold matches no event in its test logs", what)
            continue
        attack_events = [seen[k] for k in sorted(seen)]
        item_cat = _item_category(category, attack_events)
        if item_cat != category:
            logsource = LOGSOURCES[item_cat]
            rule = rule.replace("category: registry_event", f"category: {item_cat}", 1)
            cat_ok = _category_filter(item_cat)
        else:
            logsource = probe_ls
        rng = _rng(ctx, det.id)
        if len(attack_events) > MAX_ATTACK_EVENTS:
            attack_events = sorted(
                rng.sample(attack_events, MAX_ATTACK_EVENTS), key=_event_key
            )

        # Normal events: same category, from logs of other parent techniques; for
        # train and dev only logs dated before the cutoff.
        parents = {parent_technique_id(t) for t in techs} | {
            parent_technique_id(t) for t in log_techs
        }
        allowed = {
            p
            for p in (available if extra is None else available | channel_logs)
            if p not in logs
            and not ({parent_technique_id(t) for t in refs[p].techniques} & parents)
            and (
                split == "test" or bool(refs[p].date and refs[p].date < ctx.cutoff_date)
            )
        }

        cands_hard, cands_rest = [], []
        if extra is None:
            attack_keys = {_event_key(e) for e in attack_events}
            hard = {_hard_key(item_cat, e) for e in attack_events}
            for key in pool_keys.get(_base_cat(item_cat), []):
                ev = pool[_base_cat(item_cat)][key]
                if not cat_ok(ev) or key in attack_keys:
                    continue
                if pool_logs[_base_cat(item_cat)][key].isdisjoint(allowed):
                    continue
                (cands_hard if _hard_key(item_cat, ev) in hard else cands_rest).append(ev)
        else:
            attack_behaviours = {extra.behaviour_key(e) for e in seen.values()}
            hard = {
                f: {_file_name(e.get(f)) for e in attack_events} - {""} for f in extra.hard_fields
            }
            for key, by_log in sorted(behaviours.get(extra.name, {}).items()):
                source = next((p for p in sorted(by_log) if p in allowed), None)
                if source is None or key in attack_behaviours:
                    continue
                ev = by_log[source]
                is_hard = any(_file_name(ev.get(f)) in values for f, values in hard.items())
                (cands_hard if is_hard else cands_rest).append(ev)
        n_hard = min(len(cands_hard), int(NORMAL_CANDIDATES * HARD_NEGATIVE_SHARE))
        chosen = rng.sample(cands_hard, n_hard) if n_hard else []
        n_rest = min(len(cands_rest), NORMAL_CANDIDATES - n_hard)
        chosen += rng.sample(cands_rest, n_rest) if n_rest else []
        quiet = [ev for ev in chosen if not matches(ev)]
        gold_hits = len(chosen) - len(quiet)
        if not quiet:
            drops.add("no normal events", what)
            continue
        if gold_hits > MAX_GOLD_NORMAL_HIT_SHARE * len(chosen):
            drops.add(
                "gold fires on over 10% of normal candidates", f"{what}: {gold_hits}"
            )
            continue
        if extra is not None:
            # Hard negatives take at most their share of the kept events, so that the rest
            # of normal behaviour is always sampled too.
            hard_keys = {_event_key(e) for e in cands_hard}
            near = [e for e in quiet if _event_key(e) in hard_keys]
            share = int(MAX_NORMAL_EVENTS * HARD_NEGATIVE_SHARE)
            quiet = near[:share] + [e for e in quiet if _event_key(e) not in hard_keys] + near[share:]
        normal_events = sorted(quiet[:MAX_NORMAL_EVENTS], key=_event_key)
        if extra is not None and len(normal_events) < min_normal:
            drops.add("normal pool below the floor", f"{what}: {len(normal_events)}")
            continue

        hint = behaviour_hint(det.name)
        if not hint:
            drops.add("empty behaviour hint", what)
            continue
        item = Item(
            id=f"t19_{split}_{det.id}_seed{ctx.seed}",
            task=TASK_ID,
            split=split,
            prompt=build_prompt(
                technique, tech_name, logsource, item_cat, hint,
                fields=extra.prompt_fields() if extra else None,
                system=SYSTEM_PROMPT if extra is None or extra.channel == SYSMON_CHANNEL
                else SYSTEM_PROMPT.replace("Sysmon field names", "event field names"),
            ),
            answer=canonical_answer_json({"rule": rule}),
            meta=ItemMeta(
                source=DETECTIONS_SOURCE,
                source_id=det.id,
                date=det.creation_date,
                license=LICENSE,
                generator_version=GENERATOR_VERSION,
                train_ok=split != "test",
                extra=ctx.meta_extra(
                    technique=technique,
                    logsource=logsource,
                    detection_path=det.path,
                    detection_name=det.name,
                    attack_logs=logs,
                    attack_events=attack_events,
                    normal_events=normal_events,
                    attack_events_total=len(seen),
                    attack_share_of_test_log=round(len(seen) / max(total_cat, 1), 4),
                    normal_gold_hits_dropped=gold_hits,
                    normal_hard_negative_candidates=n_hard,
                    event_source=ATTACK_DATA_SOURCE,
                ),
            ),
        )
        # The gold rule must earn full credit on its own item under the real scorer.
        result = score(item, item.answer)
        if result.score < 1.0:
            drops.add(
                "gold scores below 1.0", f"{what}: {result.score} {result.details}"
            )
            continue
        items.append(item)
    LAST_DROPS.reasons.update(drops.reasons)
    LAST_DROPS.examples.update(drops.examples)
    LAST_DROPS.by_detection.update(drops.by_detection)
    return items


def _cat_of(event: dict[str, Any]) -> str:
    eid = event["EventID"]
    if eid == 1:
        return "process_creation"
    if eid == 11:
        return "file_event"
    return "registry_event"


def _base_cat(category: str) -> str:
    return "registry_event" if category.startswith("registry") else category

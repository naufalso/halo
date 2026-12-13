"""Windows event categories added to t19 after Stage 3 (benchmark scale-up, task D).

``cybercti.tasks.t19.generate`` uses them only when passed in ``extra_categories``; the
frozen build never does. Each category keeps one normal event per distinct behaviour
(``key_fields``), so an item's normal events are that many different behaviours.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cybercti.data.attack_data import MAX_VALUE_CHARS, SYSMON_CHANNEL, iter_windows_events

# Fewest normal events of an item of a new category (b1_rules.md): a rule that fires on 1% of
# normal behaviour misses all 300 with probability below 5%.
MIN_NORMAL_EVENTS = 300


@dataclass(frozen=True)
class EventCategory:
    name: str  # internal name, unique
    channel: str  # lower case
    event_ids: tuple[int, ...]
    fields: tuple[str, ...]
    logsource: tuple[tuple[str, str], ...]
    key_fields: tuple[str, ...]  # distinct values of these make a distinct behaviour
    hard_fields: tuple[str, ...]  # a hard negative shares the file name of one of these with an attack event

    def logsource_dict(self) -> dict[str, str]:
        return dict(self.logsource)

    def prompt_fields(self) -> str:
        return ", ".join(("EventID", *self.fields))

    def behaviour_key(self, event: dict[str, Any]) -> str:
        return repr((event["EventID"], *(str(event.get(f, "")).lower() for f in self.key_fields)))


def _sysmon(name: str, event_id: int, fields: tuple[str, ...], key: tuple[str, ...],
            hard: tuple[str, ...]) -> EventCategory:
    return EventCategory(
        name, SYSMON_CHANNEL, (event_id,), fields, (("product", "windows"), ("category", name)), key, hard
    )


SYSMON_NEW: tuple[EventCategory, ...] = (
    _sysmon(
        "image_load", 7,
        ("Image", "ImageLoaded", "OriginalFileName", "Description", "Product", "Company", "Signed",
         "Signature", "SignatureStatus", "User"),
        ("Image", "ImageLoaded"), ("ImageLoaded", "Image"),
    ),
    _sysmon(
        "network_connection", 3,
        ("Image", "User", "Protocol", "Initiated", "SourceIp", "SourcePort", "DestinationIp",
         "DestinationHostname", "DestinationPort"),
        ("Image", "DestinationIp", "DestinationPort"), ("Image", "DestinationPort"),
    ),
    _sysmon("dns_query", 22, ("Image", "QueryName", "QueryStatus", "QueryResults", "User"),
            ("Image", "QueryName"), ("Image", "QueryName")),
    _sysmon(
        "process_access", 10,
        ("SourceImage", "TargetImage", "GrantedAccess", "CallTrace", "SourceUser", "TargetUser"),
        ("SourceImage", "TargetImage", "GrantedAccess"), ("TargetImage", "SourceImage"),
    ),
)


def load_category_events(log_path: Path, categories: tuple[EventCategory, ...]) -> list[dict[str, Any]]:
    """Trimmed events of the given categories, in file order."""
    by_id = {i: c for c in categories for i in c.event_ids}
    if not by_id:
        return []
    events = []
    for event in iter_windows_events(log_path.read_text(encoding="utf-8", errors="replace")):
        category = by_id.get(event.get("EventID"))  # type: ignore[arg-type]
        if category is None:
            continue
        channel = str(event.get("Channel", "")).lower()
        if channel and channel != category.channel:
            continue
        out: dict[str, Any] = {"EventID": event["EventID"]}
        for name in category.fields:
            value = event.get(name)
            if value is not None and value != "":
                out[name] = str(value)[:MAX_VALUE_CHARS]
        events.append(out)
    return events


POWERSHELL_CHANNEL = "microsoft-windows-powershell/operational"
SECURITY_CHANNEL = "security"

WINDOWS_B2: tuple[EventCategory, ...] = (
    EventCategory(
        "ps_script", POWERSHELL_CHANNEL, (4104,), ("ScriptBlockText", "Path"),
        (("product", "windows"), ("category", "ps_script")), ("ScriptBlockText",), (),
    ),
    EventCategory(
        "security_4688", SECURITY_CHANNEL, (4688,),
        ("NewProcessName", "CommandLine", "ParentProcessName", "SubjectUserName", "SubjectDomainName",
         "TargetUserName", "TokenElevationType", "MandatoryLabel"),
        (("product", "windows"), ("service", "security")), ("NewProcessName", "CommandLine"),
        ("NewProcessName", "ParentProcessName"),
    ),
)

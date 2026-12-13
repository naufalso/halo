# 02 Tasks

Minerva (arXiv 2602.00513) defines 16 CTI tasks. Its repo and data have no license, so we rebuild every task from public sources and never copy Minerva data. We add 3 tasks, for 19. Tasks 10 and 11 are test only because SigmaHQ rules are under DRL 1.1.

| ID | Task | Input → output | Scorer | Split |
| --- | --- | --- | --- | --- |
| t01 | CVE → exploitation technique | CVE text → ATT&CK technique (CTID Mappings Explorer) | Technique rule | train/test |
| t02 | CVE → primary impact | CVE text → technique | Technique rule | train/test |
| t03 | CVE + primary impact → secondary impact | CVE text + technique → technique | Technique rule | train/test |
| t04 | CVE → CWE | CVE text → CWE set | CWE soft F1 | train/test |
| t05 | CVE → CVSS v3.1 vector | CVE text → vector | CVSS rule | train/test |
| t06 | CVE → CVSS v4.0 vector (new) | CVE text → vector | CVSS rule | train/test |
| t07 | Sentinel KQL rule → technique | Rule → technique | Technique rule | train/test |
| t08 | Splunk SPL detection → technique | Detection → technique | Technique rule | train/test |
| t09 | Atomic Red Team procedure → technique | Procedure (input only) → technique | Technique rule | train/test |
| t10 | Sigma rule → technique | Rule → technique | Technique rule | test only |
| t11 | Sigma rule → tactics | Rule → tactic set | Set F1 | test only |
| t12 | ATT&CK procedure example → technique | Sentence → technique | Technique rule | train/test |
| t13 | Procedure example → tactics | Sentence → tactic set | Set F1 | train/test |
| t14 | Procedure example → mitigations | Sentence → mitigation set | Mitigation soft F1 | train/test |
| t15 | Attribution | Group description, names and aliases hidden → ranked groups | Attribution rule | train/test |
| t16 | CAPEC example → attack pattern | Example → CAPEC ID | CAPEC rule | train/test |
| t17 | CAPEC example → CWE | Example → CWE set | CWE soft F1 | train/test |
| t18 | Cited actor profile (new) | Dossier of about 30 numbered sentences about one group, mixed with distractors from other groups → techniques, each citing sentence IDs | Cited profile rule | train/test |
| t19 | Sigma rule writing (new; downstream) | Technique + log source → Sigma rule | Sigma execution rule | train/test if ready by Sun Dec 6, else test only |

## Reply formats

Every reply is JSON.

| Tasks | Reply |
| --- | --- |
| Technique tasks | `{"technique": "T1059.001"}` |
| t11, t13 | `{"tactics": ["TA0002", "TA0005"]}` |
| t04, t17 | `{"cwe": ["CWE-79"]}` |
| t05, t06 | `{"vector": "CVSS:3.1/AV:N/AC:L/..."}` |
| t14 | `{"mitigations": ["M1042"]}` |
| t15 | `{"groups": ["...", "..."]}`, ranked, at most 3 |
| t16 | `{"capec": "CAPEC-66"}` |
| t18 | `{"claims": [{"technique": "T1566.001", "evidence": ["s3", "s7"]}]}` |
| t19 | `{"rule": "<Sigma YAML>"}` |

## Item format

One JSONL row per item; matches Halo's `prompt` and `answer` fields.

- `id`
- `task`
- `split` (train, dev, test)
- `prompt` (list of chat messages)
- `answer` (the gold answer as a JSON string)
- `meta` (source, source_id, date, license, generator_version)

Generators must be deterministic given a seed, because Halo's judges use them to make fresh items. Test items come from records dated after the base model's training cutoff.

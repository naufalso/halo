# 06 Data sources and licensing

## Licensing rules

- Our code, pipelines, datasets and evals: Apache 2.0.
- Public training data uses our own generators, model outputs whose terms allow release, and third-party sources under Apache-2.0, MIT, CC0, US government work, CC-BY-4.0, ODC-By, CC-BY-SA-4.0, the NVIDIA Open Model License, the CVE Terms of Use or the MITRE CWE, CAPEC and ATT&CK Terms of Use (notice kept). Third-party rows keep their own license, notice and per-source license table (CC-BY-SA in its own config); none are relabelled Apache 2.0; see "Third-party training data" and "Data scale-up v2 policy and task registry updates" in decisions.md.
- Web collection distinguishes Tier-1 from Tier-2 sources: Tier-1 (US-gov public domain and open-license catalogs and advisories) may be used and rewritten directly; Tier-2 (vendor CTI blogs) uses structured fact extraction and LLM synthesis only, with raw scrapes kept local and never published.
- Test only, never in training: SigmaHQ rules (DRL 1.1), CTIBench and AthenaBench (CC BY-NC-SA), Minerva's data (no license), and anything whose license is unclear until checked.
- Record every source in `data/manifests/sources.yaml` with URL, version, date fetched, license and whether it may be used in training.
- Deduplicate training data against every benchmark and test item (exact, 13-gram and MinHash) and publish the contamination report.

## Sources to collect

Licenses to be checked and recorded one by one.

- MITRE ATT&CK Enterprise STIX bundle (groups, techniques, software, mitigations, dated procedure examples)
- CWE with the CWE-1000 research view
- CAPEC
- NVD CVE records (CVSS v3.1 and v4.0, CWE)
- CTID Mappings Explorer (CVE to ATT&CK)
- Azure-Sentinel detections
- splunk/security_content
- Atomic Red Team (input text only)
- splunk/attack_data (logs for t19)
- CISA advisories on the same groups
- MITRE ATT&CK Mobile and ICS 17.1 STIX bundles, and CISA ICS advisories in CSAF form (US government work), added Dec 11 for the v5 knowledge MCQ rows
- MISP galaxy clusters written by the MISP Project, under the repository licence CC0-1.0 or BSD-2-Clause (the repo has no per-cluster licence field, so CC-BY-SA clusters and clusters from other authors are excluded), added Dec 11 with user approval
- SigmaHQ in a separate test-only folder

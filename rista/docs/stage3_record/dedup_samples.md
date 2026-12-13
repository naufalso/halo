# Dedup removal samples (final freeze)

Seeded sample (seed 42) of up to 2 removals per reason and task from `dedup/removed_ids.jsonl`. Each shows the removed train or dev item's prompt (user message), the matched item's file and ID, and the longest word span the two share. The matched item's own text is not copied (test and benchmark text stays out of the repository); the shared span is also in the train item.

Reasons: `exact` (same normalised prompt), `ngram` (a 13-gram shared after template removal, or MinHash Jaccard 0.8; the score is the share of the train item's 13-grams that match), `train_exact` (duplicate inside train/dev), `cve_id` (the train item's subject CVE is in a test or benchmark item), `sentence_exact` (a shared whole line or two distinctive sentences), `answer_ngram` (a t19 gold rule shares a 13-gram with a SigmaHQ test rule).

## answer_ngram / t19: `t19_train_55d8741c-fa32-4692-8109-410304961eb8_seed42`

- Matched: `data/processed/benchmarks/sigmahq_t10_test.jsonl` `sigmahq_t10_0076`, score 0.081481
- Gold answer span shared (3 words): "a Microsoft Office" (literal span only; the matcher compares lowercased tokens without punctuation or line breaks, so the overlapping 13-gram or sentence is longer than this)
- Removed item prompt:

```text
Technique: T1566.001 (Spearphishing Attachment)
Log source: product: windows, category: process_creation
Behaviour to detect: Windows Office Product Spawned Uncommon Process
Event fields available: EventID, Image, CommandLine, ParentImage, ParentCommandLine, OriginalFileName, CurrentDirectory, User, IntegrityLevel, Description, Product, Company

Write a Sigma rule for this behaviour. Use exactly this log source, tag the rule with attack.t1566.001, and keep the detection specific enough to avoid matching normal activity.
Output JSON format: {"rule": "<Sigma rule as YAML text>"}
```

## answer_ngram / t19: `t19_train_f28e787e-69ca-480e-9f98-ab970e6d4bcc_seed42`

- Matched: `data/processed/benchmarks/sigmahq_t10_test.jsonl` `sigmahq_t10_0076`, score 0.098214
- Gold answer span shared (1 words): "Windows" (literal span only; the matcher compares lowercased tokens without punctuation or line breaks, so the overlapping 13-gram or sentence is longer than this)
- Removed item prompt:

```text
Technique: T1566.001 (Spearphishing Attachment)
Log source: product: windows, category: process_creation
Behaviour to detect: Windows Office Product Spawned Rundll32 With No DLL
Event fields available: EventID, Image, CommandLine, ParentImage, ParentCommandLine, OriginalFileName, CurrentDirectory, User, IntegrityLevel, Description, Product, Company

Write a Sigma rule for this behaviour. Use exactly this log source, tag the rule with attack.t1566.001, and keep the detection specific enough to avoid matching normal activity.
Output JSON format: {"rule": "<Sigma rule as YAML text>"}
```

## cve_id / t01: `t01_train_CVE-2023-6548`

- Matched: `data/processed/benchmarks/cticonnect_ata.jsonl` `cticonnect_ata_0016`, score 1.0, CVE CVE-2023-6548 (against_mention)
- Removed item prompt:

```text
CVE ID: CVE-2023-6548
Description: Improper Control of Generation of Code ('Code Injection') in NetScaler ADC and NetScaler Gateway allows an attacker with access to NSIP, CLIP or SNIP with management interface to perform Authenticated (low privileged) remote code execution on Management Interface.

Which ATT&CK technique does an adversary use to exploit this vulnerability? Give one technique or sub-technique ID.
Output JSON format: {"technique": "Txxxx.xxx"}
```

## cve_id / t01: `t01_train_CVE-2019-3396`

- Matched: `data/processed/benchmarks/athenabench_ckt.jsonl` `athenabench_ckt_0323`, score 1.0, CVE CVE-2019-3396 (against_mention)
- Removed item prompt:

```text
CVE ID: CVE-2019-3396
Description: The Widget Connector macro in Atlassian Confluence Server before version 6.6.12 (the fixed version for 6.6.x), from version 6.7.0 before 6.12.3 (the fixed version for 6.12.x), from version 6.13.0 before 6.13.3 (the fixed version for 6.13.x), and from version 6.14.0 before 6.14.2 (the fixed version for 6.14.x), allows remote attackers to achieve path traversal and remote code execution on a Confluence Server or Data Center instance via server-side template injection.

Which ATT&CK technique does an adversary use to exploit this vulnerability? Give one techniqu ...
```

## cve_id / t02: `t02_train_CVE-2019-18935`

- Matched: `data/processed/benchmarks/cticonnect_ata.jsonl` `cticonnect_ata_0062`, score 1.0, CVE CVE-2019-18935 (against_mention)
- Removed item prompt:

```text
CVE ID: CVE-2019-18935
Description: Progress Telerik UI for ASP.NET AJAX through 2019.3.1023 contains a.NET deserialization vulnerability in the RadAsyncUpload function. This is exploitable when the encryption keys are known due to the presence of CVE-2017-11317 or CVE-2017-11357, or other means. Exploitation can result in remote code execution. (As of 2020.1.114, a default setting prevents the exploit. In 2019.3.1023, but not earlier versions, a non-default setting can prevent exploitation.)

Which ATT&CK technique is the primary impact of exploiting this vulnerability? Give one technique or  ...
```

## cve_id / t02: `t02_train_CVE-2019-11510`

- Matched: `data/processed/benchmarks/athenabench_ckt.jsonl` `athenabench_ckt_0870`, score 1.0, CVE CVE-2019-11510 (against_mention)
- Removed item prompt:

```text
CVE ID: CVE-2019-11510
Description: In Pulse Secure Pulse Connect Secure (PCS) 8.2 before 8.2R12.1, 8.3 before 8.3R7.1, and 9.0 before 9.0R3.4, an unauthenticated remote attacker can send a specially crafted URI to perform an arbitrary file reading vulnerability.

Which ATT&CK technique is the primary impact of exploiting this vulnerability? Give one technique or sub-technique ID.
Output JSON format: {"technique": "Txxxx.xxx"}
```

## cve_id / t03: `t03_train_CVE-2018-17900`

- Matched: `data/processed/benchmarks/athenabench_ckt.jsonl` `athenabench_ckt_2816`, score 1.0, CVE CVE-2018-17900 (against_mention)
- Removed item prompt:

```text
CVE ID: CVE-2018-17900
Description: Yokogawa STARDOM Controllers FCJ, FCN-100, FCN-RTU, FCN-500, All versions R4.10 and prior, The web application improperly protects credentials which could allow an attacker to obtain credentials for remote access to controllers.
Primary impact technique(s): T1552 (Unsecured Credentials)

Given the primary impact above, which ATT&CK technique is a secondary impact of exploiting this vulnerability? Give one technique or sub-technique ID that is not one of the primary impact techniques.
Output JSON format: {"technique": "Txxxx.xxx"}
```

## cve_id / t03: `t03_train_CVE-2023-43770`

- Matched: `data/processed/benchmarks/athenabench_taa.jsonl` `athenabench_taa_0018`, score 1.0, CVE CVE-2023-43770 (against_mention)
- Removed item prompt:

```text
CVE ID: CVE-2023-43770
Description: Roundcube before 1.4.14, 1.5.x before 1.5.4, and 1.6.x before 1.6.3 allows XSS via text/plain e-mail messages with crafted links because of program/lib/Roundcube/rcube_string_replacer.php behavior.
Primary impact technique(s): T1059 (Command and Scripting Interpreter)

Given the primary impact above, which ATT&CK technique is a secondary impact of exploiting this vulnerability? Give one technique or sub-technique ID that is not one of the primary impact techniques.
Output JSON format: {"technique": "Txxxx.xxx"}
```

## cve_id / t04: `t04_train_CVE-2017-6050`

- Matched: `data/processed/benchmarks/athenabench_ckt.jsonl` `athenabench_ckt_2677`, score 1.0, CVE CVE-2017-6050 (against_mention)
- Removed item prompt:

```text
CVE ID: CVE-2017-6050
Description: A SQL Injection issue was discovered in Ecava IntegraXor Versions 5.2.1231.0 and prior. The application fails to properly validate user input, which may allow for an unauthenticated attacker to remotely execute arbitrary code in the form of SQL queries.

Which CWE weaknesses does this vulnerability have? List every CWE ID that applies.
Output JSON format: {"cwe": ["CWE-xxx"]}
```

## cve_id / t04: `t04_train_CVE-2025-31613`

- Matched: `data/processed/benchmarks/athenabench_rcm.jsonl` `athenabench_rcm_1615`, score 1.0, CVE CVE-2025-31613 (against_subject)
- Removed item prompt:

```text
CVE ID: CVE-2025-31613
Description: vulnerability in Aboobacker. AB Google Map Travel ab-google-map-travel allows Cross Site Request Forgery.This issue affects AB Google Map Travel: from n/a through <= 4.6.

Which CWE weaknesses does this vulnerability have? List every CWE ID that applies.
Output JSON format: {"cwe": ["CWE-xxx"]}
```

## cve_id / t05: `t05_train_CVE-2019-14869`

- Matched: `data/processed/stage3/2025-07-01/tasks/t04_test.jsonl` `t04_test_CVE-2026-112177`, score 1.0, CVE CVE-2019-14869 (against_mention)
- Removed item prompt:

```text
CVE ID: CVE-2019-14869
Description: A flaw was found in all versions of ghostscript 9.x before 9.50, where the `.charkeys` procedure, where it did not properly secure its privileged calls, enabling scripts to bypass `-dSAFER` restrictions. An attacker could abuse this flaw by creating a specially crafted PostScript file that could escalate privileges within the Ghostscript and access files outside of restricted areas or execute commands.

Give the CVSS v3.1 base vector for this vulnerability, with the base metrics only, in this order: AV, AC, PR, UI, S, C, I, A.
Output JSON format: {"vector":  ...
```

## cve_id / t05: `t05_train_CVE-2025-23987`

- Matched: `data/processed/benchmarks/athenabench_rcm.jsonl` `athenabench_rcm_1440`, score 1.0, CVE CVE-2025-23987 (against_subject)
- Removed item prompt:

```text
CVE ID: CVE-2025-23987
Description: Improper Neutralization of Input During Web Page Generation ('Cross-site Scripting') vulnerability in codegearthemes Designer designer allows DOM-Based XSS.This issue affects Designer: from n/a through <= 1.6.4.

Give the CVSS v3.1 base vector for this vulnerability, with the base metrics only, in this order: AV, AC, PR, UI, S, C, I, A.
Output JSON format: {"vector": "CVSS:3.1/AV:_/AC:_/PR:_/UI:_/S:_/C:_/I:_/A:_"}
```

## cve_id / t06: `t06_train_CVE-2017-12741`

- Matched: `data/processed/benchmarks/athenabench_ckt.jsonl` `athenabench_ckt_2672`, score 1.0, CVE CVE-2017-12741 (against_mention)
- Removed item prompt:

```text
CVE ID: CVE-2017-12741
Description: Specially crafted packets sent to port 161/udp could cause a denial of service condition. The affected devices must be restarted manually.

Give the CVSS v4.0 base vector for this vulnerability, with the base metrics only, in this order: AV, AC, AT, PR, UI, VC, VI, VA, SC, SI, SA.
Output JSON format: {"vector": "CVSS:4.0/AV:_/AC:_/AT:_/PR:_/UI:_/VC:_/VI:_/VA:_/SC:_/SI:_/SA:_"}
```

## cve_id / t06: `t06_dev_CVE-2022-30230`

- Matched: `data/processed/benchmarks/athenabench_ckt.jsonl` `athenabench_ckt_2665`, score 1.0, CVE CVE-2022-30230 (against_mention)
- Removed item prompt:

```text
CVE ID: CVE-2022-30230
Description: A vulnerability has been identified in SICAM GridEdge (Classic) (All versions < V2.6.6). The affected application does not require authenticated access for privileged functions. This could allow an unauthenticated attacker to create a new user with administrative permissions.

Give the CVSS v4.0 base vector for this vulnerability, with the base metrics only, in this order: AV, AC, AT, PR, UI, VC, VI, VA, SC, SI, SA.
Output JSON format: {"vector": "CVSS:4.0/AV:_/AC:_/AT:_/PR:_/UI:_/VC:_/VI:_/VA:_/SC:_/SI:_/SA:_"}
```

## exact / t07: `t07_train_4d9d00b9-31a6-49e4-88c1-9e68277053ac`

- Matched: `data/processed/stage3/2025-07-01/tasks/t07_test.jsonl` `t07_test_4d9d00b9-31a6-49e4-88c1-9e68277053ad`, score 1.0
- Shared span (50 words): "Rule name: Cloudflare - XSS probing pattern in request Description: Detects XSS probing patterns. KQL query: ```kql let s_threshold = 3; Cloudflare | where HttpRequestMethod in~ ('POST', 'PUT') | extend susp_ch = countof(ClientRequestURI, '%00') | where ClientRequestURI matches regex @'(alert\()|(alert\%28)|(String\.fromCharCode\()|(expression\(alert)' or susp_ch > s_threshold | extend CompleteUrl = strcat(HttpRequestHeaderHost,ClientRequestPath) ```"
- Removed item prompt:

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Rule name: Cloudflare - XSS probing pattern in request
Description: Detects XSS probing patterns.

KQL query:
```kql
let s_threshold = 3;
Cloudflare
| where HttpRequestMethod in~ ('POST', 'PUT')
| extend susp_ch = countof(ClientRequestURI, '%00')
| where ClientRequestURI matches regex @'(alert\()|(alert\%28)|(String\.fromCharCode\()|(expression\(alert)' or susp_ch > s_threshold 
| extend CompleteUrl = strcat(HttpRequestHeaderHost,ClientRequestPath)
```
```

## exact / t07: `t07_train_7313352a-09f6-4a84-88bd-6f17f1cbeb8f`

- Matched: `data/processed/stage3/2025-07-01/tasks/t07_test.jsonl` `t07_test_7313352a-09f6-4a84-88bd-6f17f1cbeb88`, score 1.0
- Shared span (68 words): "Rule name: Cloudflare - Unexpected POST requests Description: Detects post requests to unusual extensions. KQL query: ```kql Cloudflare | where HttpRequestMethod in~ ('POST', 'PUT') | where tostring(HttpStatusCode) startswith '2' | where DstBytes != 0 or SrcBytes != 0 | extend fe = extract(@'.*(\.\w+)$', 1, ClientRequestURI) | where fe in~ ('.jpg', '.jpeg', '.gif', '.png', '.icon', '.ico', '.xml', '.swf', '.svg', '.ppt', '.pttx', '.doc', '.docx', '.rtf', '.pdf', '.tif', '.zip', '.mov') ```"
- Removed item prompt:

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Rule name: Cloudflare - Unexpected POST requests
Description: Detects post requests to unusual extensions.

KQL query:
```kql
Cloudflare
| where HttpRequestMethod in~ ('POST', 'PUT')
| where tostring(HttpStatusCode) startswith '2'
| where DstBytes != 0 or SrcBytes != 0
| extend fe = extract(@'.*(\.\w+)$', 1, ClientRequestURI)
| where fe in~ ('.jpg', '.jpeg', '.gif', '.png', '.icon', '.ico', '.xml', '.swf', '.svg', '.ppt', '.pttx', '.doc', '.docx', '.rtf', '.pdf', '.tif', '.zip', '.mov')
```
```

## ngram / t01: `t01_train_CVE-2019-3799`

- Matched: `data/processed/stage3/2025-07-01/tasks/t04_test.jsonl` `t04_test_CVE-2026-40982`, score 0.188406
- Shared span (22 words): "files through the spring-cloud-config-server module. A malicious user, or attacker, can send a request using a specially crafted URL that can lead"
- Removed item prompt:

```text
CVE ID: CVE-2019-3799
Description: Spring Cloud Config, versions 2.1.x prior to 2.1.2, versions 2.0.x prior to 2.0.4, and versions 1.4.x prior to 1.4.6, and older unsupported versions allow applications to serve arbitrary configuration files through the spring-cloud-config-server module. A malicious user, or attacker, can send a request using a specially crafted URL that can lead a directory traversal attack.

Which ATT&CK technique does an adversary use to exploit this vulnerability? Give one technique or sub-technique ID.
Output JSON format: {"technique": "Txxxx.xxx"}
```

## ngram / t01: `t01_train_CVE-2023-49897`

- Matched: `data/processed/stage3/2025-07-01/tasks/t04_test.jsonl` `t04_test_CVE-2026-82796`, score 0.34375
- Shared span (22 words): "If this vulnerability is exploited, an arbitrary OS command may be executed by an attacker who can log in to the product."
- Removed item prompt:

```text
CVE ID: CVE-2023-49897
Description: An OS command injection vulnerability exists in AE1021PE firmware version 2.0.9 and earlier and AE1021 firmware version 2.0.9 and earlier. If this vulnerability is exploited, an arbitrary OS command may be executed by an attacker who can log in to the product.

Which ATT&CK technique does an adversary use to exploit this vulnerability? Give one technique or sub-technique ID.
Output JSON format: {"technique": "Txxxx.xxx"}
```

## ngram / t02: `t02_train_CVE-2024-34102`

- Matched: `data/processed/stage3/2025-07-01/tasks/t05_test.jsonl` `t05_test_CVE-2025-49535`, score 0.159091
- Shared span (19 words): "and earlier are affected by an Improper Restriction of XML External Entity Reference ('XXE') vulnerability that could result in"
- Removed item prompt:

```text
CVE ID: CVE-2024-34102
Description: Adobe Commerce versions 2.4.7, 2.4.6-p5, 2.4.5-p7, 2.4.4-p8 and earlier are affected by an Improper Restriction of XML External Entity Reference ('XXE') vulnerability that could result in arbitrary code execution. An attacker could exploit this vulnerability by sending a crafted XML document that references external entities. Exploitation of this issue does not require user interaction.

Which ATT&CK technique is the primary impact of exploiting this vulnerability? Give one technique or sub-technique ID.
Output JSON format: {"technique": "Txxxx.xxx"}
```

## ngram / t02: `t02_dev_CVE-2020-1141`

- Matched: `data/processed/stage3/2025-07-01/tasks/t04_test.jsonl` `t04_test_CVE-2026-94525`, score 0.013333
- Shared span (13 words): "run a specially crafted application. The security update addresses the vulnerability by correcting"
- Removed item prompt:

```text
CVE ID: CVE-2020-1141
Description: An information disclosure vulnerability exists in the way that the Windows Graphics Device Interface (GDI) handles objects in memory, allowing an attacker to retrieve information from a targeted system. By itself, the information disclosure does not allow arbitrary code execution; however, it could allow arbitrary code to be run if the attacker uses it in combination with another vulnerability. To exploit this vulnerability, an attacker would have to log on to an affected system and run a specially crafted application. The security update addresses the vulner ...
```

## ngram / t03: `t03_train_CVE-2023-4966`

- Matched: `data/processed/stage3/2025-07-01/tasks/t03_test.jsonl` `t03_test_CVE-2025-6543`, score 0.208333
- Shared span (9 words): "in NetScaler ADC and NetScaler Gateway when configured as"
- Removed item prompt:

```text
CVE ID: CVE-2023-4966
Description: Sensitive information disclosure in NetScaler ADC and NetScaler Gateway when configured as a Gateway (VPN virtual server, ICA Proxy, CVPN, RDP Proxy) or AAA virtual server.
Primary impact technique(s): T1005 (Data from Local System)

Given the primary impact above, which ATT&CK technique is a secondary impact of exploiting this vulnerability? Give one technique or sub-technique ID that is not one of the primary impact techniques.
Output JSON format: {"technique": "Txxxx.xxx"}
```

## ngram / t03: `t03_train_CVE-2018-15444`

- Matched: `data/processed/stage3/2025-07-01/tasks/t04_test.jsonl` `t04_test_CVE-2026-20224`, score 0.05
- Shared span (14 words): "vulnerability is due to improper handling of XML External Entity (XXE) entries when parsing"
- Removed item prompt:

```text
CVE ID: CVE-2018-15444
Description: A vulnerability in the web-based user interface of Cisco Energy Management Suite Software could allow an authenticated, remote attacker to gain read and write access to information that is stored on an affected system. The vulnerability is due to improper handling of XML External Entity (XXE) entries when parsing certain XML files. An attacker could exploit this vulnerability by convincing a user of an affected system to import a crafted XML file with malicious entries, which could allow the attacker to read and write files within the affected application.
P ...
```

## ngram / t04: `t04_train_CVE-2025-46713`

- Matched: `data/processed/stage3/2025-07-01/tasks/t04_test.jsonl` `t04_test_CVE-2025-54422`, score 0.111111
- Shared span (15 words): "Description: Sandboxie is a sandbox-based isolation software for 32-bit and 64-bit Windows NT-based operating systems."
- Removed item prompt:

```text
CVE ID: CVE-2025-46713
Description: Sandboxie is a sandbox-based isolation software for 32-bit and 64-bit Windows NT-based operating systems. Starting in version 0.0.1 and prior to 1.15.12, API_SET_SECURE_PARAM may have an arithmetic overflow deep in the memory allocation subsystem that would lead to a smaller allocation than requested, and a buffer overflow. Version 1.15.12 fixes the issue.

Which CWE weaknesses does this vulnerability have? List every CWE ID that applies.
Output JSON format: {"cwe": ["CWE-xxx"]}
```

## ngram / t04: `t04_train_CVE-2025-21099`

- Matched: `data/processed/stage3/2025-07-01/tasks/t04_test.jsonl` `t04_test_CVE-2025-20099`, score 0.363636
- Shared span (15 words): "software may allow an authenticated user to potentially enable escalation of privilege via local access."
- Removed item prompt:

```text
CVE ID: CVE-2025-21099
Description: Uncontrolled search path for some Intel(R) Graphics software may allow an authenticated user to potentially enable escalation of privilege via local access.

Which CWE weaknesses does this vulnerability have? List every CWE ID that applies.
Output JSON format: {"cwe": ["CWE-xxx"]}
```

## ngram / t05: `t05_train_CVE-2025-32720`

- Matched: `data/processed/stage3/2025-07-01/tasks/t04_test.jsonl` `t04_test_CVE-2025-55325`, score 0.111111
- Shared span (13 words): "in Windows Storage Management Provider allows an authorized attacker to disclose information locally."
- Removed item prompt:

```text
CVE ID: CVE-2025-32720
Description: Out-of-bounds read in Windows Storage Management Provider allows an authorized attacker to disclose information locally.

Give the CVSS v3.1 base vector for this vulnerability, with the base metrics only, in this order: AV, AC, PR, UI, S, C, I, A.
Output JSON format: {"vector": "CVSS:3.1/AV:_/AC:_/PR:_/UI:_/S:_/C:_/I:_/A:_"}
```

## ngram / t05: `t05_train_CVE-2024-40770`

- Matched: `data/processed/stage3/2025-07-01/tasks/t04_test.jsonl` `t04_test_CVE-2025-43188`, score 0.192308
- Shared span (16 words): "Description: A permissions issue was addressed with additional restrictions. This issue is fixed in macOS Sequoia"
- Removed item prompt:

```text
CVE ID: CVE-2024-40770
Description: A permissions issue was addressed with additional restrictions. This issue is fixed in macOS Sequoia 15. A non-privileged user may be able to modify restricted network settings.

Give the CVSS v3.1 base vector for this vulnerability, with the base metrics only, in this order: AV, AC, PR, UI, S, C, I, A.
Output JSON format: {"vector": "CVSS:3.1/AV:_/AC:_/PR:_/UI:_/S:_/C:_/I:_/A:_"}
```

## ngram / t06: `t06_train_CVE-2025-40651`

- Matched: `data/processed/stage3/2025-07-01/tasks/t06_test.jsonl` `t06_test_CVE-2026-4816`, score 0.473684
- Shared span (23 words): "This vulnerability can be exploited to steal sensitive user data, such as session cookies, or to perform actions on behalf of the user."
- Removed item prompt:

```text
CVE ID: CVE-2025-40651
Description: Reflected Cross-Site Scripting (XSS) vulnerability in Real Easy Store. This vulnerability allows an attacker to execute JavaScript code in the victim's browser by sending the victim a malicious URL using the keyword parameter in /index.php?a=search. This vulnerability can be exploited to steal sensitive user data, such as session cookies, or to perform actions on behalf of the user.

Give the CVSS v4.0 base vector for this vulnerability, with the base metrics only, in this order: AV, AC, AT, PR, UI, VC, VI, VA, SC, SI, SA.
Output JSON format: {"vector": "CVS ...
```

## ngram / t06: `t06_train_CVE-2024-9876`

- Matched: `data/processed/benchmarks/athenabench_rcm.jsonl` `athenabench_rcm_0913`, score 0.5625
- Shared span (19 words): "vulnerability in ABB ANC, ABB ANC-L, ABB ANC-mini.This issue affects ANC: through 1.1.4; ANC-L: through 1.1.4; ANC-mini: through 1.1.4."
- Removed item prompt:

```text
CVE ID: CVE-2024-9876
Description: Modification of Assumed-Immutable Data (MAID) vulnerability in ABB ANC, ABB ANC-L, ABB ANC-mini.This issue affects ANC: through 1.1.4; ANC-L: through 1.1.4; ANC-mini: through 1.1.4.

Give the CVSS v4.0 base vector for this vulnerability, with the base metrics only, in this order: AV, AC, AT, PR, UI, VC, VI, VA, SC, SI, SA.
Output JSON format: {"vector": "CVSS:4.0/AV:_/AC:_/AT:_/PR:_/UI:_/VC:_/VI:_/VA:_/SC:_/SI:_/SA:_"}
```

## ngram / t07: `t07_train_bfb1c90f-8006-4325-98be-c7fffbc254d6`

- Matched: `data/processed/stage3/2025-07-01/tasks/t07_test.jsonl` `t07_test_3fbc20a4-04c4-464e-8fcb-6667f53e4987`, score 0.01992
- Shared span (18 words): "| extend OS = DeviceDetail.operatingSystem, Browser = DeviceDetail.browser | extend StatusCode = tostring(Status.errorCode), StatusDetails = tostring(Status.additionalDetails) | extend"
- Removed item prompt:

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Rule name: Distributed Password cracking attempts in Microsoft Entra ID
Description: Identifies distributed password cracking attempts from the Microsoft Entra ID SigninLogs.
The query looks for unusually high number of failed password attempts coming from multiple locations for a user account.
References: https://docs.microsoft.com/azure/active-directory/reports-monitoring/reference-sign-ins-error-codes
50053   Account is locked because the user tried to sign in too many times with an incorrect user ID or password.
50055   Invalid password, ente ...
```

## ngram / t07: `t07_train_6ff0e16e-5999-11ec-bf63-0242ac130002`

- Matched: `data/processed/stage3/2025-07-01/tasks/t07_test.jsonl` `t07_test_fc50076a-0275-43d5-b9dd-38346c061f68`, score 0.3
- Shared span (26 words): "- Multiple user agents for single source Description: Detects requests with different user agents from one source in short timeframe. KQL query: ```kql let threshold ="
- Removed item prompt:

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Rule name: GWorkspace - Multiple user agents for single source
Description: Detects requests with different user agents from one source in short timeframe.

KQL query:
```kql
let threshold = 5;
GWorkspaceActivityReports
| where isnotempty(UserAgentOriginal)
| summarize user_ua = makeset(UserAgentOriginal) by SrcIpAddr, bin(TimeGenerated, 5m)
| where array_length(user_ua) > threshold
| extend IPCustomEntity = SrcIpAddr
```
```

## ngram / t08: `t08_dev_f1c07594-a141-11eb-8407-acde48001122`

- Matched: `data/processed/stage3/2025-07-01/tasks/t08_test.jsonl` `t08_test_29798d45-c9c7-4240-a5ef-d7648c016024`, score 0.03125
- Shared span (13 words): "SPL query: ```spl | tstats `security_content_summariesonly` count min(_time) as firstTime max(_time) as lastTime"
- Removed item prompt:

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Detection name: DLLHost with no Command Line Arguments with Network
Description: The following analytic detects instances of DLLHost.exe running without
command line arguments while establishing a network connection.
This behavior is identified using Endpoint Detection and Response (EDR) telemetry,
focusing on process execution and network activity data.
It is significant because DLLHost.exe typically runs with specific arguments,
and its absence can indicate malicious activity, such as Cobalt Strike usage.
If confirmed malicious, this activity c ...
```

## ngram / t08: `t08_train_4c2d198b-da58-48d7-ba27-9368732d0054`

- Matched: `data/processed/stage3/2025-07-01/tasks/t08_test.jsonl` `t08_test_8976744a-ae7a-46a4-8128-690df85c2af4`, score 0.175824
- Shared span (19 words): "process_exec process_guid process_name query query_count reply_code_id signature signature_id src user_id vendor_product QueryName QueryResults QueryStatus | `security_content_ctime(firstTime)` | `security_content_ctime(lastTime)` ```"
- Removed item prompt:

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Detection name: Windows Multi hop Proxy TOR Website Query
Description: The following analytic identifies DNS queries to known TOR proxy websites, such as "*.torproject.org" and "www.theonionrouter.com". It leverages Sysmon EventCode 22 to detect these queries by monitoring DNS query events from endpoints. This activity is significant because adversaries often use TOR proxies to disguise the source of their malicious traffic, making it harder to trace their actions. If confirmed malicious, this behavior could indicate an attempt to obfuscate netwo ...
```

## ngram / t09: `t09_train_e62d23ef-3153-4837-8625-fa4a3829134d`

- Matched: `data/processed/stage3/2025-07-01/tasks/t08_test.jsonl` `t08_test_f6332409-abeb-42f8-b6a7-76201bdc7a0a`, score 0.141026
- Shared span (22 words): "Adversaries create new users so that their malicious activity does not interrupt the normal functions of the compromised users and can remain"
- Removed item prompt:

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Test name: Azure AD - Create a new user
Description: Creates a new user in Azure AD. Upon successful creation, a new user will be created. Adversaries create new users so that their malicious activity does not interrupt the normal functions of the compromised users and can remain undetected for a long time.
Executor: powershell

Command:
```text
Connect-AzureAD
$userprincipalname = "#{userprincipalname}"
$username = "#{username}"      
$password = "#{password}"
$PasswordProfile = New-Object -TypeName Microsoft.Open.AzureAD.Model.PasswordProfile
$ ...
```

## ngram / t09: `t09_train_7e47ee60-9dd1-4269-9c4f-97953b183268`

- Matched: `data/processed/stage3/2025-07-01/tasks/t09_test.jsonl` `t09_test_6e8dea32-206e-482c-bdfa-f1ca6a737258`, score 0.137931
- Shared span (5 words): "decrypted by Snake's kernel driver." (literal span only; the matcher compares lowercased tokens without punctuation or line breaks, so the overlapping 13-gram or sentence is longer than this)
- Removed item prompt:

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Test name: Snake Malware Encrypted crmlog file
Description: The following Atomic Test will create a file with a specific name and sets its attributes to Hidden, System, and Archive. This was related to the Snake Malware campaign and is later decrypted by Snake's kernel driver.
[Snake Malware - CISA](https://media.defense.gov/2023/May/09/2003218554/-1/-1/0/JOINT_CSA_HUNTING_RU_INTEL_SNAKE_MALWARE_20230509.PDF)
Executor: powershell

Command:
```text
$file = New-Item $env:windir\registration\04e53197-72be-4dd8-88b1-533fe6eed577.04e53197-72be-4dd8-88 ...
```

## ngram / t12: `t12_train_relationship--9f918c84-29ac-4769-ba94-6b46c8ccb950`

- Matched: `data/processed/stage3/2025-07-01/tasks/t12_test.jsonl` `t12_test_relationship--4d4ae685-f7bc-4944-84be-6428f3e757f6`, score 0.25
- Shared span (9 words): "can identify the geographical location of a victim host."
- Removed item prompt:

```text
Procedure example:
Crimson can identify the geographical location of a victim host.

Reply format: {"technique": "Txxxx or Txxxx.xxx"}
```

## ngram / t12: `t12_train_relationship--827bdd59-c6b9-43fe-9004-ab9a740e323a`

- Matched: `data/processed/stage3/2025-07-01/tasks/t12_test.jsonl` `t12_test_relationship--3475a2ad-4cb7-4ec0-bb36-6e60355a03c3`, score 0.090909
- Shared span (2 words): "Procedure example:" (literal span only; the matcher compares lowercased tokens without punctuation or line breaks, so the overlapping 13-gram or sentence is longer than this)
- Removed item prompt:

```text
Procedure example:
Lumma Stealer has created registry keys to maintain persistence using `HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Run`.

Reply format: {"technique": "Txxxx or Txxxx.xxx"}
```

## ngram / t13: `t13_train_relationship--446a0478-5f02-4f0d-ac42-8cb5654008e0`

- Matched: `data/processed/benchmarks/t18_test.jsonl` `t18_test_G1041_seed42`, score 0.571429
- Shared span (17 words): "Sea Turtle built adversary-in-the-middle DNS servers to impersonate legitimate services that were later used to capture credentials."
- Removed item prompt:

```text
Procedure example:
Sea Turtle built adversary-in-the-middle DNS servers to impersonate legitimate services that were later used to capture credentials.

Reply format: {"tactics": ["TAxxxx"]}
```

## ngram / t13: `t13_train_relationship--664df356-e939-4705-9e94-85721d5a53ef`

- Matched: `data/processed/benchmarks/ctibench_ate.jsonl` `ctibench_ate_0053`, score 0.25
- Shared span (14 words): "Akira executes from the Windows command line and can take various arguments for execution."
- Removed item prompt:

```text
Procedure example:
Akira executes from the Windows command line and can take various arguments for execution.

Reply format: {"tactics": ["TAxxxx"]}
```

## ngram / t14: `t14_train_relationship--6cbe59bb-e66e-456e-b230-5880ae6fd5ac`

- Matched: `data/processed/benchmarks/ctibench_ate.jsonl` `ctibench_ate_0050`, score 0.454545
- Shared span (15 words): "Ninja loaders can be side-loaded with legitimate and signed executables including the VLC.exe media player."
- Removed item prompt:

```text
Procedure example:
Ninja loaders can be side-loaded with legitimate and signed executables including the VLC.exe media player.

Reply format: {"mitigations": ["Mxxxx"]}
```

## ngram / t14: `t14_train_relationship--0d383bcc-2aea-4044-a3ff-b42f7b47ecde`

- Matched: `data/processed/benchmarks/t18_test.jsonl` `t18_test_G1047_seed42`, score 0.571429
- Shared span (20 words): "Velvet Ant has tunneled traffic from victims through an internal, compromised host to proxy communications to command and control nodes."
- Removed item prompt:

```text
Procedure example:
Velvet Ant has tunneled traffic from victims through an internal, compromised host to proxy communications to command and control nodes.

Reply format: {"mitigations": ["Mxxxx"]}
```

## ngram / t15: `t15_train_G0012_b1`

- Matched: `data/processed/benchmarks/ctibench_mcq.jsonl` `ctibench_mcq_0158`, score 0.047619
- Shared span (11 words): "used a virus that propagates by infecting executables stored on shared"
- Removed item prompt:

```text
Procedure examples attributed to one threat group:
1. [GROUP] has used a keylogger.
2. [GROUP] used a virus that propagates by infecting executables stored on shared drives.
3. [GROUP]'s selective infector modifies executables stored on removable media as a method of spreading across computers.
4. [GROUP] has used malware that repeatedly checks the mouse cursor position to determine if a real user is on the system.
5. [GROUP] has used code-signing certificates on its malware that are either forged due to weak keys or stolen. [GROUP] has also stolen certificates and signed backdoors and downloa ...
```

## ngram / t15: `t15_train_G0129_b3`

- Matched: `data/processed/stage3/2025-07-01/tasks/t15_test.jsonl` `t15_test_G0094_b0`, score 0.004566
- Shared span (13 words): "[GROUP] has used an additional filename extension to hide the true file type."
- Removed item prompt:

```text
Procedure examples attributed to one threat group:
1. [GROUP] has used mshta.exe to launch collection scripts.
2. [GROUP] has gathered system information using `systeminfo`.
3. [GROUP] has used an additional filename extension to hide the true file type.
4. [GROUP] has sent malicious files requiring direct victim interaction to execute. [GROUP] has also leveraged executable files that display decoy documents to the victim to provide a resemblance of legitimacy with customized themes related to the victim.
5. [GROUP] has leveraged the legitimate email marketing service SMTP2Go for phishing camp ...
```

## ngram / t16: `t16_train_CAPEC-552_ex2`

- Matched: `data/processed/benchmarks/redsage_cti.jsonl` `redsage_cti_1646`, score 0.103448
- Shared span (17 words): "the boot sectors of a hard drive, including the Master Boot Record (MBR) and Volume Boot Record"
- Removed item prompt:

```text
Attack example:
Similar to a rootkit, a bootkit is a malware variant that modifies the boot sectors of a hard drive, including the Master Boot Record (MBR) and Volume Boot Record (VBR). Adversaries may use bootkits to persist on systems at a layer below the operating system, which may make it difficult to perform full remediation unless an organization suspects one was used and can act accordingly.

Reply format: {"capec": "CAPEC-<number>"}
```

## ngram / t16: `t16_train_CAPEC-644_ex1`

- Matched: `data/processed/stage3/2025-07-01/tasks/t16_test.jsonl` `t16_test_CAPEC-653_ex1`, score 0.867347
- Shared span (81 words): "from a target system. The attack entailed sending Universal Naming Convention (UNC) paths within the Zoom chat window of an unprotected Zoom call. If the victim clicked on the link, their Windows usernames and the corresponding Net-NTLM-v2 hashes were sent to the address contained in the link. The adversary was then able to infiltrate and laterally move within the Windows domain by passing the acquired credentials to shared network resources. This further provided adversaries with access to Outlook servers and ..."
- Removed item prompt:

```text
Attack example:
Adversaries exploited the Zoom video conferencing application during the 2020 COVID-19 pandemic to exfiltrate Windows domain credential hash value pairs from a target system. The attack entailed sending Universal Naming Convention (UNC) paths within the Zoom chat window of an unprotected Zoom call. If the victim clicked on the link, their Windows usernames and the corresponding Net-NTLM-v2 hashes were sent to the address contained in the link. The adversary was then able to infiltrate and laterally move within the Windows domain by passing the acquired credentials to shared net ...
```

## ngram / t17: `t17_train_CAPEC-644_ex1`

- Matched: `data/processed/stage3/2025-07-01/tasks/t17_test.jsonl` `t17_test_CAPEC-653_ex1`, score 0.867347
- Shared span (81 words): "from a target system. The attack entailed sending Universal Naming Convention (UNC) paths within the Zoom chat window of an unprotected Zoom call. If the victim clicked on the link, their Windows usernames and the corresponding Net-NTLM-v2 hashes were sent to the address contained in the link. The adversary was then able to infiltrate and laterally move within the Windows domain by passing the acquired credentials to shared network resources. This further provided adversaries with access to Outlook servers and ..."
- Removed item prompt:

```text
Attack example:
Adversaries exploited the Zoom video conferencing application during the 2020 COVID-19 pandemic to exfiltrate Windows domain credential hash value pairs from a target system. The attack entailed sending Universal Naming Convention (UNC) paths within the Zoom chat window of an unprotected Zoom call. If the victim clicked on the link, their Windows usernames and the corresponding Net-NTLM-v2 hashes were sent to the address contained in the link. The adversary was then able to infiltrate and laterally move within the Windows domain by passing the acquired credentials to shared net ...
```

## ngram / t17: `t17_train_CAPEC-70_ex3`

- Matched: `data/processed/benchmarks/aptner_ner.jsonl` `aptner_ner_0220`, score 0.851852
- Shared span (16 words): "passwords and in the third instance the latest security update had not been applied to the"
- Removed item prompt:

```text
Attack example:
In April 2019, adversaries attacked several popular IoT devices (a VOIP phone, an office printer, and a video decoder) across multiple customer locations. An investigation conducted by the Microsoft Security Resposne Center (MSRC) discovered that these devices were used to gain initial access to corporate networks. In two of the cases, the passwords for the devices were deployed without changing the default manufacturer’s passwords and in the third instance the latest security update had not been applied to the device.

Reply format: {"cwe": ["CWE-<number>"]}
```

## ngram / t18: `t18_train_G1046_seed42`

- Matched: `data/processed/benchmarks/t18_test.jsonl` `t18_test_G1046_seed42`, score 0.00241
- Shared span (12 words): "s6: Storm-1811 has locally staged captured credentials for subsequent manual exfiltration. s7:"
- Removed item prompt:

```text
Target group: Storm-1811
Output JSON format: {"claims": [{"technique": "Txxxx.xxx", "evidence": ["s1"]}]}

Dossier:
s1: APT1 listed connected network shares.
s2: Molerats decompresses ZIP files once on the victim machine.
s3: Volt Typhoon has employed Ping to check network connectivity.
s4: Storm-1811 has used PowerShell for multiple purposes, such as using PowerShell scripts executing in an infinite loop to create an SSH connection to a command and control server.
s5: Magic Hound has removed mailbox export requests from compromised Exchange servers.
s6: Storm-1811 has locally staged captured  ...
```

## sentence_exact / t04: `t04_train_CVE-2025-29962`

- Matched: `data/processed/stage3/2025-07-01/tasks/t04_test.jsonl` `t04_test_CVE-2025-53131`, score 0.5, match type `line`
- Shared span (17 words): "Description: Heap-based buffer overflow in Windows Media allows an unauthorized attacker to execute code over a network."
- Removed item prompt:

```text
CVE ID: CVE-2025-29962
Description: Heap-based buffer overflow in Windows Media allows an unauthorized attacker to execute code over a network.

Which CWE weaknesses does this vulnerability have? List every CWE ID that applies.
Output JSON format: {"cwe": ["CWE-xxx"]}
```

## sentence_exact / t04: `t04_train_CVE-2025-24080`

- Matched: `data/processed/stage3/2025-07-01/tasks/t04_test.jsonl` `t04_test_CVE-2025-49695`, score 0.5, match type `line`
- Shared span (15 words): "Description: Use after free in Microsoft Office allows an unauthorized attacker to execute code locally."
- Removed item prompt:

```text
CVE ID: CVE-2025-24080
Description: Use after free in Microsoft Office allows an unauthorized attacker to execute code locally.

Which CWE weaknesses does this vulnerability have? List every CWE ID that applies.
Output JSON format: {"cwe": ["CWE-xxx"]}
```

## sentence_exact / t05: `t05_train_CVE-2025-30386`

- Matched: `data/processed/stage3/2025-07-01/tasks/t04_test.jsonl` `t04_test_CVE-2025-49695`, score 0.5, match type `line`
- Shared span (15 words): "Description: Use after free in Microsoft Office allows an unauthorized attacker to execute code locally."
- Removed item prompt:

```text
CVE ID: CVE-2025-30386
Description: Use after free in Microsoft Office allows an unauthorized attacker to execute code locally.

Give the CVSS v3.1 base vector for this vulnerability, with the base metrics only, in this order: AV, AC, PR, UI, S, C, I, A.
Output JSON format: {"vector": "CVSS:3.1/AV:_/AC:_/PR:_/UI:_/S:_/C:_/I:_/A:_"}
```

## sentence_exact / t05: `t05_train_CVE-2023-51726`

- Matched: `data/processed/benchmarks/ctibench_rcm.jsonl` `ctibench_rcm_0214`, score 0.4, match type `line`
- Shared span (69 words): "This vulnerability exist in Skyworth Router CM5100, version 4.1.1.24, due to insufficient validation of user supplied input for the SMTP Server Name parameter at its web interface. A remote attacker could exploit this vulnerability by supplying specially crafted input to the parameter at the web interface of the vulnerable targeted system. Successful exploitation of this vulnerability could allow the attacker to perform stored XSS attacks on the targeted system."
- Removed item prompt:

```text
CVE ID: CVE-2023-51726
Description: This vulnerability exist in Skyworth Router CM5100, version 4.1.1.24, due to insufficient validation of user supplied input for the SMTP Server Name parameter at its web interface. A remote attacker could exploit this vulnerability by supplying specially crafted input to the parameter at the web interface of the vulnerable targeted system. Successful exploitation of this vulnerability could allow the attacker to perform stored XSS attacks on the targeted system.

Give the CVSS v3.1 base vector for this vulnerability, with the base metrics only, in this order ...
```

## sentence_exact / t06: `t06_train_CVE-2025-5618`

- Matched: `data/processed/stage3/2025-07-01/tasks/t04_test.jsonl` `t04_test_CVE-2026-9526`, score 0.5, match type `sentences`
- Shared span (8 words): "This vulnerability affects unknown code of the file"
- Removed item prompt:

```text
CVE ID: CVE-2025-5618
Description: A vulnerability classified as critical was found in PHPGurukul Online Fire Reporting System 1.2. This vulnerability affects unknown code of the file /admin/edit-team.php. The manipulation of the argument teamid leads to sql injection. The attack can be initiated remotely. The exploit has been disclosed to the public and may be used.

Give the CVSS v4.0 base vector for this vulnerability, with the base metrics only, in this order: AV, AC, AT, PR, UI, VC, VI, VA, SC, SI, SA.
Output JSON format: {"vector": "CVSS:4.0/AV:_/AC:_/AT:_/PR:_/UI:_/VC:_/VI:_/VA:_/SC:_/S ...
```

## sentence_exact / t06: `t06_train_CVE-2025-4703`

- Matched: `data/processed/stage3/2025-07-01/tasks/t04_test.jsonl` `t04_test_CVE-2025-7479`, score 0.5, match type `sentences`
- Shared span (28 words): "Description: A vulnerability has been found in PHPGurukul Vehicle Parking Management System 1.13 and classified as critical. Affected by this vulnerability is an unknown functionality of the file"
- Removed item prompt:

```text
CVE ID: CVE-2025-4703
Description: A vulnerability has been found in PHPGurukul Vehicle Parking Management System 1.13 and classified as critical. Affected by this vulnerability is an unknown functionality of the file /admin/admin-profile.php. The manipulation of the argument contactnumber leads to sql injection. The attack can be launched remotely. The exploit has been disclosed to the public and may be used.

Give the CVSS v4.0 base vector for this vulnerability, with the base metrics only, in this order: AV, AC, AT, PR, UI, VC, VI, VA, SC, SI, SA.
Output JSON format: {"vector": "CVSS:4.0/AV ...
```

## sentence_exact / t12: `t12_train_relationship--db52ebfc-92b0-446d-9712-0b5c09e5e566`

- Matched: `data/processed/benchmarks/t18_test.jsonl` `t18_test_G0125_seed42`, score 1.0, match type `line`
- Shared span (10 words): "Velvet Ant has transferred tools within victim environments using SMB."
- Removed item prompt:

```text
Procedure example:
Velvet Ant has transferred tools within victim environments using SMB.

Reply format: {"technique": "Txxxx or Txxxx.xxx"}
```

## sentence_exact / t12: `t12_train_relationship--612d9ccc-07ab-44fd-b970-869e9a730b02`

- Matched: `data/processed/benchmarks/t18_test.jsonl` `t18_test_G0047_seed42`, score 1.0, match type `line`
- Shared span (10 words): "Sea Turtle has used tools such as Adminer during intrusions."
- Removed item prompt:

```text
Procedure example:
Sea Turtle has used tools such as Adminer during intrusions.

Reply format: {"technique": "Txxxx or Txxxx.xxx"}
```

## sentence_exact / t13: `t13_train_relationship--7e464bad-e53e-4300-9bff-62d91fb9bf00`

- Matched: `data/processed/benchmarks/t18_test.jsonl` `t18_test_G0094_seed42`, score 1.0, match type `line`
- Shared span (10 words): "Kimsuky has used LLMs to better understand publicly reported vulnerabilities."
- Removed item prompt:

```text
Procedure example:
Kimsuky has used LLMs to better understand publicly reported vulnerabilities.

Reply format: {"tactics": ["TAxxxx"]}
```

## sentence_exact / t13: `t13_train_relationship--e3189323-c5f2-46c4-8912-36a09f3317ad`

- Matched: `data/processed/benchmarks/t18_test.jsonl` `t18_test_G0065_seed42`, score 1.0, match type `line`
- Shared span (7 words): "Leviathan has obfuscated code using gzip compression."
- Removed item prompt:

```text
Procedure example:
Leviathan has obfuscated code using gzip compression.

Reply format: {"tactics": ["TAxxxx"]}
```

## sentence_exact / t14: `t14_train_relationship--5afc74e6-789b-4402-89d2-cc7be1994cf5`

- Matched: `data/processed/benchmarks/t18_test.jsonl` `t18_test_G0125_seed42`, score 1.0, match type `line`
- Shared span (6 words): "HAFNIUM has exfitrated data from OneDrive."
- Removed item prompt:

```text
Procedure example:
HAFNIUM has exfitrated data from OneDrive.

Reply format: {"mitigations": ["Mxxxx"]}
```

## sentence_exact / t14: `t14_train_relationship--24f5e8ad-02e9-43d5-9f82-cd9cc1b7a7b6`

- Matched: `data/processed/benchmarks/t18_test.jsonl` `t18_test_G0047_seed42`, score 1.0, match type `line`
- Shared span (10 words): "HAFNIUM has abused compromised credentials to exfiltrate data from SharePoint."
- Removed item prompt:

```text
Procedure example:
HAFNIUM has abused compromised credentials to exfiltrate data from SharePoint.

Reply format: {"mitigations": ["Mxxxx"]}
```

## train_exact / t12: `t12_train_relationship--e039e3d4-2e3d-4e6e-902e-5e1834abe8e4`

- Matched: `data/processed/stage3/2025-07-01/tasks/t12_train.jsonl` `t12_train_relationship--18d4782f-0e33-4bf5-b0a2-8dc04cacb617`, score 1.0
- Shared span (14 words): "Procedure example: Some Orz versions have an embedded DLL known as MockDll that uses"
- Removed item prompt:

```text
Procedure example:
Some Orz versions have an embedded DLL known as MockDll that uses process hollowing and Regsvr32 to execute another payload.

Reply format: {"technique": "Txxxx or Txxxx.xxx"}
```

## train_exact / t13: `t13_train_relationship--e039e3d4-2e3d-4e6e-902e-5e1834abe8e4`

- Matched: `data/processed/stage3/2025-07-01/tasks/t13_train.jsonl` `t13_train_relationship--18d4782f-0e33-4bf5-b0a2-8dc04cacb617`, score 1.0
- Shared span (14 words): "Procedure example: Some Orz versions have an embedded DLL known as MockDll that uses"
- Removed item prompt:

```text
Procedure example:
Some Orz versions have an embedded DLL known as MockDll that uses process hollowing and Regsvr32 to execute another payload.

Reply format: {"tactics": ["TAxxxx"]}
```

## train_exact / t14: `t14_train_relationship--e039e3d4-2e3d-4e6e-902e-5e1834abe8e4`

- Matched: `data/processed/stage3/2025-07-01/tasks/t14_train.jsonl` `t14_train_relationship--18d4782f-0e33-4bf5-b0a2-8dc04cacb617`, score 1.0
- Shared span (14 words): "Procedure example: Some Orz versions have an embedded DLL known as MockDll that uses"
- Removed item prompt:

```text
Procedure example:
Some Orz versions have an embedded DLL known as MockDll that uses process hollowing and Regsvr32 to execute another payload.

Reply format: {"mitigations": ["Mxxxx"]}
```


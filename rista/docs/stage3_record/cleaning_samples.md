# Answer-leak cleaning samples (final freeze, train items)

What the generators remove from prompts so the answer is not in the input. Raw NVD descriptions next to the cleaned t04 to t06 prompt text are in `nvd_cleaning_before_after.md`. Below: train prompts where cleaning acted.

## t07: ATT&CK IDs, tags and URLs masked (4 train items with a change marker)

- `t07_train_44da53c3-f3b0-4b70-afff-f79275cb9442` answer `{"technique": "T1133"}` {'gold_name_in_text': False}

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Rule name: Jamf Protect - Network Threats
Description: Creates an incident based based on Jamf Protect's Network Threat Event Stream alerts.

KQL query:
```kql
JamfProtectThreatEvents
| where EventResult == "Blocked"
    and isnotempty(EventSeverity)
| extend Tactics = "Initial Access"
| extend Techniques = "[TECHNIQUE_ID]"
```
```

- `t07_train_fbff0a97-1972-4df8-a78c-254ccb9879ef` answer `{"technique": "T1110"}` {'gold_name_in_text': False}

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Rule name: Samsung Knox - Password Lockout Events
Description: When maximum password attempts have been reached, and the Knox device is locked out. This is based on a threshold set in the MDM device policy

KQL query:
```kql
Samsung_Knox_User_CL 
| where Name == "PASSWORD_LOCKOUT"
and MitreTtp has "[TECHNIQUE_ID]"
```
```

- `t07_train_12134de5-361b-427c-a1a0-d43f40a593c4` answer `{"technique": "T1558.003"}` {'gold_name_in_text': True}

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Rule name: Detect Potential Kerberoast Activities
Description: This query aim to detect if someone requests service tickets (where count => maxcount)
The query requires trimming to set a baseline level for MaxCount  
Mitre Technique: Kerberoasting ([TECHNIQUE_ID])
@MattiasBorg82

KQL query:
```kql
let MaxCount = 70; //Number of requests per 2 minute timeframe, depending on org size.
IdentityLogonEvents
| where ActionType == "LogonSuccess"
| where Protocol == "Kerberos"
| extend json = todynamic(parse_json(tostring(AdditionalFields)))
| extend SPN = json.Spns,
       AttackTechniques = json.AttackTechniques
      | project-away json
| where isno ...
```

- `t07_train_215e89ca-cdbc-4661-b8b2-7041f6ecc7fb` answer `{"technique": "T1548"}` {'gold_name_in_text': False}

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Rule name: Samsung Knox - Application Privilege Escalation or Change Events
Description: When a Knox mobile app has transitioned from an acceptable uid/esuid/fsuid to a different, non-App id.

KQL query:
```kql
Samsung_Knox_Process_CL 
| where Name == "PROCESS_PRIVILEGE_ESCALATION"
| where MitreTtp has "[TECHNIQUE_ID]"
```
```

## t08: ATT&CK IDs, tags and URLs masked (1 train items with a change marker)

- `t08_train_1c21fed1-7000-4a2e-9105-5aaafa437247` answer `{"technique": "T1550.004"}` {'gold_name_in_text': True}

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Detection name: Okta Multiple Failed Requests to Access Applications
Description: The following analytic detects multiple failed attempts to access applications in Okta, potentially indicating the reuse of a stolen web session cookie. It leverages Okta logs to evaluate policy and SSO events, aggregating data by user, session, and IP. The detection triggers when more than half of the app sign-on attempts are unsuccessful across multiple applications. This activity is significant as it may indicate an attempt to bypass authentication mechanisms. If confirmed malicious, it could lead to unauthorized access to sensitive applications and data, posin ...
```

## t09: ATT&CK IDs, tags and URLs masked (174 train items with a change marker)

- `t09_train_8bebc690-18c7-4549-bc98-210f7019efff` answer `{"technique": "T1204.002"}` {'gold_name_in_text': False}

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Test name: OSTap Style Macro Execution
Description: This Test uses a VBA macro to create and execute #{jse_path} with cscript.exe. Upon execution, the .jse file launches wscript.exe.
Execution is handled by [Invoke-MalDoc](https://github.com/redcanaryco/invoke-atomicredteam/blob/master/Public/Invoke-MalDoc.ps1) to load and execute VBA code into Excel or Word documents.
This is a known execution chain observed by the OSTap downloader commonly used in TrickBot campaigns.
References:
  https://www.computerweekly.com/news/252470091/TrickBot-Trojan-switches-to-stealthy-Ostap-downloader
Executor: powershell

Command:
```text
[Net.ServicePointManager] ...
```

- `t09_train_453614d8-3ba6-4147-acc0-7ec4b3e1faef` answer `{"technique": "T1027.004"}` {'gold_name_in_text': False}

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Test name: Dynamic C# Compile
Description: When C# is compiled dynamically, a .cmdline file will be created as a part of the process. 
Certain processes are not typically observed compiling C# code, but can do so without touching disk. This can be used to unpack a payload for execution.
The exe file that will be executed is named as [TECHNIQUE_ID]_DynamicCompile.exe is contained in the 'bin' folder of this atomic, and the source code to the file is in the 'src' folder.
Upon execution, the exe will print '[TECHNIQUE_ID] Dynamic Compile'.
Executor: powershell

Command:
```text
Invoke-Expression "#{input_file}"
```
```

- `t09_train_a4b74723-5cee-4300-91c3-5e34166909b4` answer `{"technique": "T1567.002"}` {'gold_name_in_text': False}

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Test name: Exfiltrate data with rclone to cloud Storage - AWS S3
Description: This test uses rclone to exfiltrate data to a remote cloud storage instance. (AWS S3)
See https://thedfirreport.com/2022/06/16/sans-ransomware-summit-2022-can-you-detect-this/
Executor: powershell

Command:
```text
Write-Host "Deploying AWS infrastructure... " -NoNewLine
$awsAccessKey = "#{aws_access_key}"
$awsSecretKey = "#{aws_secret_key}"
cd PathToAtomicsFolder/[TECHNIQUE_ID]/src/
if ($awsAccessKey -eq "" -or $awsSecretKey -eq "") {
  $env:AWS_PROFILE = "#{aws_profile}"
} else {
  $env:AWS_ACCESS_KEY_ID = "$awsAccessKey"
  $env:AWS_SECRET_ACCESS_KEY = "$awsSecretKe ...
```

- `t09_train_a790d50e-7ebf-48de-8daa-d9367e0911d4` answer `{"technique": "T1110.004"}` {'gold_name_in_text': True}

```text
Output JSON format: {"technique": "Txxxx.xxx"}

Test name: SSH Credential Stuffing From FreeBSD
Description: Using username,password combination from a password dump to login over SSH.
Executor: sh

Command:
```text
cp $PathToAtomicsFolder/[TECHNIQUE_ID]/src/credstuffuserpass.txt /tmp/
for unamepass in $(cat /tmp/credstuffuserpass.txt);do sshpass -p `echo $unamepass | cut -d":" -f2` ssh -o 'StrictHostKeyChecking=no' `echo $unamepass | cut -d":" -f1`@#{target_host};done
```
```

## t12: ATT&CK IDs removed from procedure text (0 train items with a change marker)

No final train item needed this cleaning: ATT&CK procedure sentences in this ATT&CK release name no technique IDs. The rule stays as a safeguard.

## t13: ATT&CK IDs removed from procedure text (0 train items with a change marker)

No final train item needed this cleaning: ATT&CK procedure sentences in this ATT&CK release name no technique IDs. The rule stays as a safeguard.

## t14: ATT&CK IDs removed from procedure text (0 train items with a change marker)

No final train item needed this cleaning: ATT&CK procedure sentences in this ATT&CK release name no technique IDs. The rule stays as a safeguard.


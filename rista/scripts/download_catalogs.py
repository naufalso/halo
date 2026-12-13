"""Download public CTI reference catalogs (ATT&CK, CWE, CAPEC, CVSS v4.0) on prod."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import yaml

USER_AGENT = "CyberCTI/0.1 (RISys-Lab; defensive research)"
DEFAULT_OUT_DIR = Path("data/raw/catalogs")
DEFAULT_SOURCES_MANIFEST = Path("data/manifests/sources.yaml")

ATTACK_STIX_URL = (
    "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/"
    "enterprise-attack/enterprise-attack.json"
)
ATTACK_INDEX_URL = (
    "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/index.json"
)
CWE_ZIP_URL = "https://cwe.mitre.org/data/xml/cwec_latest.xml.zip"
CAPEC_XML_URL = "https://capec.mitre.org/data/xml/capec_latest.xml"
CVSS4_REPO_API = "https://api.github.com/repos/FIRSTdotorg/cvss-v4-calculator/contents"
CVSS4_RAW_BASE = "https://raw.githubusercontent.com/FIRSTdotorg/cvss-v4-calculator/main"
CVSS4_FALLBACK_FILES = (
    "cvss_lookup.js",
    "max_composed.js",
    "max_severity.js",
    "cvss_score.js",
    "cvss_details.js",
)


def _fetch_bytes(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _download_file(url: str, dest: Path, *, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(_fetch_bytes(url))
    tmp.replace(dest)
    return dest


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_attack_version(stix_path: Path, index_path: Path) -> str:
    try:
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        for col in index_data.get("collections", []):
            if col.get("id", "").startswith("x-mitre-collection--"):
                versions = col.get("versions", [])
                if versions and "Enterprise" in col.get("name", ""):
                    return str(versions[0].get("version", "unknown"))
    except (json.JSONDecodeError, KeyError, TypeError, OSError):
        return _extract_attack_version_from_stix(stix_path)
    return _extract_attack_version_from_stix(stix_path)


def _extract_attack_version_from_stix(stix_path: Path) -> str:
    data = json.loads(stix_path.read_text(encoding="utf-8"))
    for obj in data.get("objects", []):
        if obj.get("type") == "x-mitre-collection":
            ver = obj.get("x_mitre_version")
            if ver:
                return str(ver)
    return "unknown"


def _extract_xml_version(xml_path: Path) -> str:
    for _event, elem in ET.iterparse(xml_path, events=("start",)):
        return str(elem.attrib.get("Version", "unknown"))
    return "unknown"


def _download_cwe(cwe_dir: Path, *, force: bool = False) -> Path:
    xml_path = cwe_dir / "cwec_latest.xml"
    zip_path = cwe_dir / "cwec_latest.xml.zip"
    if xml_path.exists() and xml_path.stat().st_size > 0 and not force:
        return xml_path
    _download_file(CWE_ZIP_URL, zip_path, force=force)
    with zipfile.ZipFile(zip_path, "r") as zf:
        xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
        if not xml_names:
            raise RuntimeError(f"No XML file inside {zip_path}")
        with zf.open(xml_names[0]) as src, xml_path.open("wb") as dst:
            dst.write(src.read())
    return xml_path


def _download_cvss4(cvss_dir: Path, *, force: bool = False) -> list[Path]:
    cvss_dir.mkdir(parents=True, exist_ok=True)
    js_files: list[str] = []
    try:
        listing = json.loads(_fetch_bytes(CVSS4_REPO_API, timeout=30).decode("utf-8"))
        if isinstance(listing, list):
            js_files = [
                str(entry["name"])
                for entry in listing
                if isinstance(entry, dict)
                and str(entry.get("name", "")).endswith(".js")
            ]
    except (urllib.error.URLError, json.JSONDecodeError, KeyError, TypeError):
        js_files = []

    if not js_files:
        js_files = list(CVSS4_FALLBACK_FILES)

    downloaded: list[Path] = []
    for name in sorted(js_files):
        url = f"{CVSS4_RAW_BASE}/{name}"
        try:
            downloaded.append(_download_file(url, cvss_dir / name, force=force))
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and name in CVSS4_FALLBACK_FILES:
                continue
            raise
    if not (cvss_dir / "cvss_lookup.js").exists():
        raise RuntimeError(f"Missing cvss_lookup.js in {cvss_dir} after download")
    return downloaded


def _upsert_sources(manifest_path: Path, entries: list[dict[str, Any]]) -> None:
    if manifest_path.exists():
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    else:
        raw = {}
    existing = raw.get("sources") or []
    by_name = {
        str(item["name"]): dict(item)
        for item in existing
        if isinstance(item, dict) and "name" in item
    }
    for entry in entries:
        by_name[str(entry["name"])] = entry
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# One entry per source. Fields:\n"
        "#   name, url, version, revision (Hugging Face sources), fetched, license, train_ok\n"
    )
    body = yaml.safe_dump({"sources": list(by_name.values())}, sort_keys=False)
    manifest_path.write_text(header + body, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public CTI reference catalogs.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SOURCES_MANIFEST)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    today = datetime.date.today().isoformat()
    out_dir: Path = args.out_dir

    attack_json = _download_file(
        ATTACK_STIX_URL,
        out_dir / "attack" / "enterprise-attack.json",
        force=args.force,
    )
    attack_index = _download_file(
        ATTACK_INDEX_URL,
        out_dir / "attack" / "index.json",
        force=args.force,
    )
    attack_ver = _extract_attack_version(attack_json, attack_index)

    cwe_xml = _download_cwe(out_dir / "cwe", force=args.force)
    cwe_ver = _extract_xml_version(cwe_xml)

    capec_xml = _download_file(
        CAPEC_XML_URL,
        out_dir / "capec" / "capec_latest.xml",
        force=args.force,
    )
    capec_ver = _extract_xml_version(capec_xml)

    cvss4_files = _download_cvss4(out_dir / "cvss4", force=args.force)
    cvss4_lookup = out_dir / "cvss4" / "cvss_lookup.js"

    entries = [
        {
            "name": "mitre_attack_enterprise_stix",
            "url": ATTACK_STIX_URL,
            "version": attack_ver,
            "fetched": today,
            "license": "Apache-2.0",
            "train_ok": True,
            "sha256": _sha256_file(attack_json),
            "local_path": str(attack_json),
        },
        {
            "name": "mitre_cwe",
            "url": CWE_ZIP_URL,
            "version": cwe_ver,
            "fetched": today,
            "license": "MITRE CWE Terms of Use",
            "train_ok": True,
            "sha256": _sha256_file(cwe_xml),
            "local_path": str(cwe_xml),
        },
        {
            "name": "mitre_capec",
            "url": CAPEC_XML_URL,
            "version": capec_ver,
            "fetched": today,
            "license": "MITRE CAPEC Terms of Use",
            "train_ok": True,
            "sha256": _sha256_file(capec_xml),
            "local_path": str(capec_xml),
        },
        {
            "name": "first_cvss_v4_calculator",
            "url": "https://github.com/FIRSTdotorg/cvss-v4-calculator",
            "version": "4.0",
            "fetched": today,
            "license": "BSD-2-Clause",
            "train_ok": True,
            "sha256": _sha256_file(cvss4_lookup),
            "local_path": str(out_dir / "cvss4"),
            "files": [p.name for p in cvss4_files],
        },
    ]
    _upsert_sources(args.manifest, entries)

    for entry in entries:
        print(
            f"{entry['name']}: version={entry['version']} "
            f"path={entry['local_path']} sha256={entry['sha256'][:12]}..."
        )


if __name__ == "__main__":
    main()

"""Catalog loaders (ATT&CK, CWE, CAPEC, CVSS)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from cybercti.catalogs.attack import (
    AttackCatalog,
    AttackGroup,
    AttackMitigation,
    AttackTactic,
    AttackTechnique,
    GroupTechniqueRel,
    normalize_group_key,
    normalize_mitigation_id,
    normalize_tactic_id,
    normalize_technique_id,
    parent_technique_id,
)
from cybercti.catalogs.capec import CapecCatalog, normalize_capec_id
from cybercti.catalogs.cvss import (
    DEFAULT_CVSS4_LOOKUP,
    CvssVector,
    cvss31_base_score,
    cvss40_base_score,
    cvss_metric_credit,
    load_cvss4_lookup,
    parse_cvss31,
    parse_cvss40,
)
from cybercti.catalogs.cwe import CweCatalog, normalize_cwe_id

DEFAULT_CATALOG_DIR = Path("data/raw/catalogs")


def catalog_files(catalog_dir: str | Path = DEFAULT_CATALOG_DIR) -> dict[str, Path]:
    """Return the expected file path of each catalog under ``catalog_dir``."""
    root = Path(catalog_dir)
    return {
        "attack": root / "attack" / "enterprise-attack.json",
        "cwe": root / "cwe" / "cwec_latest.xml",
        "capec": root / "capec" / "capec_latest.xml",
        "cvss4": root / "cvss4" / "cvss_lookup.js",
    }


@dataclass(frozen=True)
class CatalogBundle:
    """Loaded reference catalogs shared across scorers and task generators."""

    attack: AttackCatalog | None = None
    cwe: CweCatalog | None = None
    capec: CapecCatalog | None = None
    cvss4_lookup: dict[str, float] | None = None

    @classmethod
    def load_default(cls, catalog_dir: str | Path = DEFAULT_CATALOG_DIR) -> CatalogBundle:
        """Load whichever catalogs exist under ``catalog_dir``."""
        files = catalog_files(catalog_dir)
        attack_path = files["attack"]
        cwe_path = files["cwe"]
        capec_path = files["capec"]
        cvss4_path = files["cvss4"]

        return cls(
            attack=AttackCatalog.from_stix_file(attack_path) if attack_path.exists() else None,
            cwe=CweCatalog.from_xml(cwe_path) if cwe_path.exists() else None,
            capec=CapecCatalog.from_xml(capec_path) if capec_path.exists() else None,
            cvss4_lookup=(
                load_cvss4_lookup(cvss4_path) if cvss4_path.exists() else DEFAULT_CVSS4_LOOKUP
            ),
        )


__all__ = [
    "DEFAULT_CATALOG_DIR",
    "DEFAULT_CVSS4_LOOKUP",
    "AttackCatalog",
    "AttackGroup",
    "AttackMitigation",
    "AttackTactic",
    "AttackTechnique",
    "CapecCatalog",
    "CatalogBundle",
    "CvssVector",
    "CweCatalog",
    "GroupTechniqueRel",
    "catalog_files",
    "cvss31_base_score",
    "cvss40_base_score",
    "cvss_metric_credit",
    "load_cvss4_lookup",
    "normalize_capec_id",
    "normalize_cwe_id",
    "normalize_group_key",
    "normalize_mitigation_id",
    "normalize_tactic_id",
    "normalize_technique_id",
    "parent_technique_id",
    "parse_cvss31",
    "parse_cvss40",
]

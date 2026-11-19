"""Uploadable rule packs: domain knowledge as validated, versioned data. AI-written plumbing.

A pack is never executed. It is parsed with yaml.safe_load, validated against
this schema and the registered rule names, then stored immutably by version.
Every result that uses a pack records its reference "pack_id@version#sha".
"""

import hashlib
import json
import os
import re
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.evaluation.rules import RULES, SEVERITIES

SLUG = r"^[a-z0-9][a-z0-9-]{0,62}$"
SHA256 = r"^[0-9a-f]{64}$"
MAX_PACK_BYTES = 512 * 1024
MAX_STRING_CHARS = 500
MAX_LIST_ITEMS = 100


class PackError(ValueError):
    """The uploaded pack is malformed or breaks the schema."""


class PackConflict(Exception):
    """A different pack is already stored under this pack_id and version."""


def _check_value(value: Any, path: str) -> None:
    if isinstance(value, str) and len(value) > MAX_STRING_CHARS:
        raise ValueError(f"{path}: string longer than {MAX_STRING_CHARS} characters")
    if isinstance(value, list):
        if len(value) > MAX_LIST_ITEMS:
            raise ValueError(f"{path}: more than {MAX_LIST_ITEMS} items")
        for i, item in enumerate(value):
            _check_value(item, f"{path}[{i}]")
    if isinstance(value, dict):
        for key, item in value.items():
            _check_value(item, f"{path}.{key}")


class Check(BaseModel):
    """One rule application. Extra keys are the rule's parameters."""

    model_config = ConfigDict(extra="allow", frozen=True)

    rule: str
    severity: str | None = None

    @model_validator(mode="after")
    def known_rule(self) -> "Check":
        if self.rule not in RULES:
            raise ValueError(f"unknown rule {self.rule!r}; available: {sorted(RULES)}")
        if self.severity is not None and self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {list(SEVERITIES)}")
        _check_value(self.model_extra or {}, self.rule)
        return self

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class Scenario(BaseModel):
    """A previously verified situation the scenario guard can match at runtime."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: str = Field(pattern=SLUG)
    category: str | None = Field(default=None, pattern=SLUG)
    example_questions: list[str] = Field(min_length=1, max_length=20)
    entities: list[str] = Field(default_factory=list, max_length=20)
    # source filename -> content_sha256 the scenario was verified against.
    source_sha256: dict[str, str] = Field(default_factory=dict)
    checks: list[Check] = Field(min_length=1, max_length=50)
    verified_by: str = Field(min_length=1, max_length=100)
    verified_at: date

    @field_validator("example_questions", "entities")
    @classmethod
    def short_nonblank(cls, values: list[str]) -> list[str]:
        for value in values:
            if not value.strip() or len(value) > MAX_STRING_CHARS:
                raise ValueError("entries must be non-blank and at most 500 characters")
        return values

    @field_validator("source_sha256")
    @classmethod
    def hex_hashes(cls, values: dict[str, str]) -> dict[str, str]:
        for name, digest in values.items():
            if not re.fullmatch(SHA256, digest):
                raise ValueError(f"source_sha256[{name!r}] must be a 64-char hex SHA-256")
        return values


class RulePack(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pack_id: str = Field(pattern=SLUG)
    version: int = Field(ge=1)
    description: str = Field(min_length=1, max_length=MAX_STRING_CHARS)
    domain: str | None = Field(default=None, max_length=100)
    category_defaults: dict[str, list[Check]] = Field(default_factory=dict)
    scenarios: list[Scenario] = Field(default_factory=list, max_length=500)

    @field_validator("category_defaults")
    @classmethod
    def slug_categories(cls, values: dict[str, list[Check]]) -> dict[str, list[Check]]:
        for name in values:
            if not re.fullmatch(SLUG, name):
                raise ValueError(f"category {name!r} must be a lowercase slug")
        return values

    @model_validator(mode="after")
    def unique_scenarios(self) -> "RulePack":
        ids = [s.scenario_id for s in self.scenarios]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate scenario_id: {duplicates}")
        return self

    def checks_for(self, category: str | None, extra: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Category defaults first, then the case's own checks."""
        defaults = self.category_defaults.get(category or "", [])
        return [check.as_dict() for check in defaults] + list(extra)


class StoredPack(BaseModel):
    pack: RulePack
    sha256: str

    @property
    def ref(self) -> str:
        return f"{self.pack.pack_id}@{self.pack.version}#{self.sha256[:12]}"


def parse_pack(text: str | bytes) -> RulePack:
    """Parse YAML or JSON (JSON is valid YAML) and validate it."""
    raw = text.encode("utf-8") if isinstance(text, str) else text
    if len(raw) > MAX_PACK_BYTES:
        raise PackError(f"pack exceeds {MAX_PACK_BYTES // 1024} KiB")
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise PackError(f"not valid YAML/JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise PackError("pack must be a mapping at the top level")
    try:
        return RulePack.model_validate(data)
    except ValueError as exc:
        raise PackError(str(exc)) from exc


def canonical_json(pack: RulePack) -> bytes:
    return json.dumps(
        pack.model_dump(mode="json", exclude_none=True),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


class PackStore:
    """<root>/<pack_id>/<version>.json, write-once. Same content again is a no-op."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, pack_id: str, version: int) -> Path:
        if not re.fullmatch(SLUG, pack_id) or type(version) is not int or version < 1:
            raise PackError("invalid pack_id or version")
        return self.root / pack_id / f"{version}.json"

    def save(self, pack: RulePack) -> StoredPack:
        data = canonical_json(pack)
        digest = hashlib.sha256(data).hexdigest()
        path = self._path(pack.pack_id, pack.version)
        if path.exists():
            existing = hashlib.sha256(path.read_bytes()).hexdigest()
            if existing != digest:
                raise PackConflict(
                    f"{pack.pack_id}@{pack.version} already exists with different content; "
                    "bump the version"
                )
            return StoredPack(pack=pack, sha256=digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, path)  # fails if another writer published first
        except FileExistsError:
            tmp.unlink()
            return self.save(pack)
        tmp.unlink()
        return StoredPack(pack=pack, sha256=digest)

    def get(self, pack_id: str, version: int | None = None) -> StoredPack:
        if version is None:
            versions = self.versions(pack_id)
            if not versions:
                raise FileNotFoundError(f"no rule pack {pack_id!r}")
            version = versions[-1]
        path = self._path(pack_id, version)
        if not path.is_file():
            raise FileNotFoundError(f"no rule pack {pack_id}@{version}")
        data = path.read_bytes()
        pack = RulePack.model_validate_json(data)
        return StoredPack(pack=pack, sha256=hashlib.sha256(data).hexdigest())

    def versions(self, pack_id: str) -> list[int]:
        if not re.fullmatch(SLUG, pack_id):
            raise PackError("invalid pack_id")
        folder = self.root / pack_id
        if not folder.is_dir():
            return []
        return sorted(int(p.stem) for p in folder.glob("*.json") if p.stem.isdigit())

    def list(self) -> list[dict[str, Any]]:
        if not self.root.is_dir():
            return []
        out = []
        for folder in sorted(self.root.iterdir()):
            if folder.is_dir() and re.fullmatch(SLUG, folder.name):
                versions = self.versions(folder.name)
                if versions:
                    latest = self.get(folder.name, versions[-1])
                    out.append(
                        {
                            "pack_id": folder.name,
                            "versions": versions,
                            "latest": latest.ref,
                            "domain": latest.pack.domain,
                            "scenarios": len(latest.pack.scenarios),
                        }
                    )
        return out

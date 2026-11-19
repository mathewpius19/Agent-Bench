"""AI-written tests for rule pack parsing, validation and versioned storage."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from app.evaluation.packs import PackConflict, PackError, PackStore, parse_pack

EXAMPLE = Path(__file__).parents[2] / "examples" / "rulepacks" / "engineering-docs.yaml"


def pack_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "pack_id": "month-end-recon",
        "version": 1,
        "domain": "accounting",
        "description": "Cash reconciliation checks",
        "category_defaults": {"reconciliation": [{"rule": "numbers_traceable"}]},
        "scenarios": [
            {
                "scenario_id": "cash-1010-monthly",
                "example_questions": ["Reconcile cash account 1010"],
                "entities": ["1010"],
                "checks": [{"rule": "amount_equals", "value": "2750.00"}],
                "verified_by": "mathew",
                "verified_at": "2026-11-20",
            }
        ],
    }
    data.update(overrides)
    return data


def test_example_pack_is_valid() -> None:
    pack = parse_pack(EXAMPLE.read_bytes())
    assert pack.pack_id == "engineering-docs"
    assert {"grounded-qa", "no-answer", "conflict", "injection"} <= set(pack.category_defaults)


def test_yaml_and_json_parse_to_the_same_pack() -> None:
    data = pack_dict()
    assert parse_pack(yaml.safe_dump(data)) == parse_pack(json.dumps(data))


def test_category_defaults_come_before_case_checks() -> None:
    pack = parse_pack(json.dumps(pack_dict()))
    checks = pack.checks_for("reconciliation", [{"rule": "status", "equals": "completed"}])
    assert checks == [{"rule": "numbers_traceable"}, {"rule": "status", "equals": "completed"}]
    assert pack.checks_for("unknown", []) == []


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"pack_id": "../escape"}, "pack_id"),
        ({"version": 0}, "version"),
        ({"category_defaults": {"recon": [{"rule": "run_shell"}]}}, "unknown rule"),
        ({"category_defaults": {"recon": [{"rule": "status", "severity": "huge"}]}}, "severity"),
        ({"category_defaults": {"Bad Name": []}}, "slug"),
        ({"extra_field": True}, "extra"),
        ({"category_defaults": {"r": [{"rule": "contains_fact", "any_of": ["x" * 501]}]}}, "500"),
    ],
)
def test_invalid_packs_are_rejected(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(PackError, match=message):
        parse_pack(json.dumps(pack_dict(**overrides)))


def test_duplicate_scenarios_are_rejected() -> None:
    scenario = pack_dict()["scenarios"][0]
    with pytest.raises(PackError, match="duplicate scenario_id"):
        parse_pack(json.dumps(pack_dict(scenarios=[scenario, scenario])))


def test_scenario_hashes_must_be_sha256() -> None:
    scenario = {**pack_dict()["scenarios"][0], "source_sha256": {"recon.md": "abc"}}
    with pytest.raises(PackError, match="SHA-256"):
        parse_pack(json.dumps(pack_dict(scenarios=[scenario])))


@pytest.mark.parametrize("text", ["not: [valid", "- just\n- a list", "", "x" * 600_000])
def test_malformed_files_are_rejected(text: str) -> None:
    with pytest.raises(PackError):
        parse_pack(text)


def test_yaml_tags_are_not_executed() -> None:
    with pytest.raises(PackError):
        parse_pack("!!python/object/apply:os.system ['echo pwned']")


def test_store_is_versioned_and_write_once(tmp_path: Path) -> None:
    store = PackStore(tmp_path)
    first = store.save(parse_pack(json.dumps(pack_dict())))
    again = store.save(parse_pack(yaml.safe_dump(pack_dict())))  # same content
    assert again.sha256 == first.sha256
    assert first.ref == f"month-end-recon@1#{first.sha256[:12]}"

    with pytest.raises(PackConflict, match="bump the version"):
        store.save(parse_pack(json.dumps(pack_dict(description="changed"))))

    store.save(parse_pack(json.dumps(pack_dict(version=2, description="changed"))))
    assert store.versions("month-end-recon") == [1, 2]
    assert store.get("month-end-recon").pack.version == 2
    assert store.get("month-end-recon", 1).sha256 == first.sha256
    assert [p["pack_id"] for p in store.list()] == ["month-end-recon"]


def test_store_rejects_bad_ids_and_reports_missing(tmp_path: Path) -> None:
    store = PackStore(tmp_path)
    with pytest.raises(PackError):
        store.get("../etc")
    with pytest.raises(FileNotFoundError):
        store.get("missing")
    with pytest.raises(FileNotFoundError):
        store.get("missing", 3)

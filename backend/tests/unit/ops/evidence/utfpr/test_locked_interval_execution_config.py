from __future__ import annotations

from pathlib import Path

from ops.evidence.utfpr.locked_test.execution_contract import (
    LockedIntervalExecutionContract,
)

_SOURCE_SHA256 = "42beb6b6bc975be5f2ce6080317a09ad943b07d4f19136ae2ded61041b3ecb35"


def test_versioned_locked_interval_execution_contract_is_loadable() -> None:
    repo_root = Path(__file__).resolve().parents[6]
    source = repo_root / "data/tests/utfpr_locked_interval_execution_v1.yaml"

    contract = LockedIntervalExecutionContract.from_yaml(
        source,
        expected_source_hash=_SOURCE_SHA256,
    )

    assert contract.contract_sha256 == (
        "1a1c212421190d7605af8653ef20c98d23f52cb7f87ee5fe8786e6b7d71550e6"
    )
    assert contract.test_sets["Set02"]["video"].file_id == ("1VLA-zGKn7RNltJlBCtCMUBJkq5Hy6iaW")
    assert contract.test_sets["Set04"]["xml"].file_id == ("1BoBrY1YqzPxjU_GDia5VjiRAvoJu8xDh")
    assert contract.test_sets["Set05"]["video"].file_id == ("1A7tl4BpDA35dXPYamEX-wxXCYDpCAE3-")

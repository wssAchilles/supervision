from __future__ import annotations

import hashlib
import os
import threading
from datetime import date
from pathlib import Path

import pytest
import yaml
from ops.evidence.core import canonical_hash

_PROFILES = (
    "baseline_regression",
    "kalman",
    "adaptive_fusion",
    "full",
)
_BLOCK_IDS = (
    "Set03:000000-000060",
    "Set03:000060-000120",
)


def test_frozen_run_index_loads_strict_utfpr_calibration_contract(tmp_path: Path) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    path = _write_index(tmp_path)

    index = FrozenRunIndex.from_yaml(path)

    assert index.schema_version == 1
    assert index.dataset_id == "utfpr"
    assert index.validation_set == "Set03"
    assert index.validation_block_seconds == 60
    assert index.authorized_test_sets == ("Set02", "Set04", "Set05")
    assert tuple(index.profiles) == _PROFILES
    assert index.profiles["full"].calibration.p50_radius == pytest.approx(0.65)
    assert index.profiles["full"].calibration.p90_radius == pytest.approx(1.8)
    assert index.profiles["full"].validation_block_ids == _BLOCK_IDS
    assert index.profiles["full"].cluster_bootstrap_iterations == 10_000
    assert index.profiles["full"].cluster_bootstrap_seed == 0
    assert index.contract_sha256 == canonical_hash(_valid_contract())
    assert index.source_hash == hashlib.sha256(path.read_bytes()).hexdigest()
    assert index.source_path == path.resolve()


def test_repository_frozen_run_index_is_historical_and_cannot_authorize() -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex, authorize_frozen_test_set

    path = Path(__file__).resolve().parents[5] / "data/tests/frozen_run_index.yaml"
    index = FrozenRunIndex.from_yaml(path)

    assert index.schema_version == 2
    assert index.lifecycle_status == "historical"
    assert index.superseded_by == "utfpr_locked_test_v1"
    with pytest.raises(ValueError, match="historical/superseded"):
        authorize_frozen_test_set(
            path,
            "Set02",
            expected_contract_sha256=index.contract_sha256,
            expected_source_hash=index.source_hash,
        )


def test_historical_index_requires_external_contract_and_superseding_protocol(
    tmp_path: Path,
) -> None:
    from ops.evidence.frozen_run_index import (
        FrozenRunIndex,
        authorize_frozen_test_set,
    )

    contract = _valid_contract()
    contract["schema_version"] = 2
    contract["lifecycle_status"] = "historical"
    contract["superseded_by"] = "utfpr_locked_test_v1"
    path = _write_index(tmp_path, contract=contract)
    index = FrozenRunIndex.from_yaml(path)

    with pytest.raises(ValueError, match="external contract anchor"):
        authorize_frozen_test_set(
            path,
            "Set02",
            expected_contract_sha256="f" * 64,
            expected_source_hash=index.source_hash,
            expected_superseded_by="utfpr_locked_test_v1",
        )

    assert (
        authorize_frozen_test_set(
            path,
            "Set02",
            expected_contract_sha256=index.contract_sha256,
            expected_source_hash=index.source_hash,
            expected_superseded_by="utfpr_locked_test_v1",
        )
        == index
    )


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX directory permissions")
def test_frozen_run_index_traverses_execute_only_parent(tmp_path: Path) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    parent = tmp_path / "execute-only"
    parent.mkdir()
    path = _write_index(parent)
    parent.chmod(0o111)
    try:
        index = FrozenRunIndex.from_yaml(path)
    finally:
        parent.chmod(0o700)

    assert index.contract_sha256 == canonical_hash(_valid_contract())


@pytest.mark.parametrize("link_kind", ["leaf", "ancestor"])
def test_frozen_run_index_rejects_symlinked_path_components(
    tmp_path: Path,
    link_kind: str,
) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    target = _write_index(real_dir)
    if link_kind == "leaf":
        path = tmp_path / "frozen_run_index.yaml"
        path.symlink_to(target)
    else:
        linked_dir = tmp_path / "linked"
        linked_dir.symlink_to(real_dir, target_is_directory=True)
        path = linked_dir / target.name

    with pytest.raises(ValueError, match="symbolic link"):
        FrozenRunIndex.from_yaml(path)


def test_frozen_run_index_rejects_directory(tmp_path: Path) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    path = tmp_path / "frozen_run_index.yaml"
    path.mkdir()

    with pytest.raises(ValueError, match="regular file"):
        FrozenRunIndex.from_yaml(path)


@pytest.mark.skipif(not Path("/dev/null").exists(), reason="requires a POSIX device file")
def test_frozen_run_index_rejects_device_file() -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    with pytest.raises(ValueError, match="regular file"):
        FrozenRunIndex.from_yaml(Path("/dev/null"))


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX FIFO support")
def test_frozen_run_index_rejects_fifo_without_blocking(tmp_path: Path) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    path = tmp_path / "frozen_run_index.yaml"
    os.mkfifo(path)
    writer = os.open(path, os.O_RDWR | os.O_NONBLOCK)
    os.write(writer, b"{}\n")
    close_writer = threading.Timer(0.05, os.close, args=(writer,))
    close_writer.start()
    try:
        with pytest.raises(ValueError, match="regular file"):
            FrozenRunIndex.from_yaml(path)
    finally:
        close_writer.join(timeout=1.0)
        assert not close_writer.is_alive()


def test_frozen_run_index_read_error_does_not_close_reused_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ops.evidence.frozen_run_index as frozen_run_index

    path = _write_index(tmp_path)
    replacement_path = tmp_path / "replacement.txt"
    replacement_path.write_bytes(b"replacement")
    real_fdopen = frozen_run_index.os.fdopen
    state: dict[str, int | bool] = {}

    class ReusingHandle:
        def __init__(self, descriptor: int) -> None:
            self.descriptor = descriptor
            self.handle = real_fdopen(descriptor, "rb")

        def __enter__(self) -> ReusingHandle:
            return self

        def __exit__(
            self,
            _exc_type: object,
            _exc: object,
            _traceback: object,
        ) -> None:
            self.handle.close()
            replacement = os.open(replacement_path, os.O_RDONLY)
            if replacement != self.descriptor:
                os.dup2(replacement, self.descriptor)
                os.close(replacement)
                replacement = self.descriptor
            state["replacement_fd"] = replacement
            state["fd_reused"] = replacement == self.descriptor

        def fileno(self) -> int:
            return self.handle.fileno()

        def read(self) -> bytes:
            raise RuntimeError("injected read failure")

    def fdopen_with_reuse(descriptor: int, mode: str) -> ReusingHandle:
        assert mode == "rb"
        return ReusingHandle(descriptor)

    monkeypatch.setattr(frozen_run_index.os, "fdopen", fdopen_with_reuse)

    with pytest.raises(RuntimeError, match="injected read failure"):
        frozen_run_index.FrozenRunIndex.from_yaml(path)

    replacement_fd = state["replacement_fd"]
    assert isinstance(replacement_fd, int)
    assert state["fd_reused"] is True
    try:
        replacement = os.read(replacement_fd, len(b"replacement"))
    except OSError:
        replacement = None
    finally:
        try:
            os.close(replacement_fd)
        except OSError:
            pass
    assert replacement == b"replacement"


@pytest.mark.parametrize(
    "container_path",
    [
        (),
        ("frozen_contract",),
        ("frozen_contract", "profiles", "full"),
        ("frozen_contract", "profiles", "full", "calibration"),
        ("frozen_contract", "profiles", "full", "cluster_bootstrap"),
    ],
)
def test_frozen_run_index_rejects_unexpected_fields(
    tmp_path: Path,
    container_path: tuple[str, ...],
) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    path = _write_index(tmp_path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    container = payload
    for key in container_path:
        container = container[key]
    container["unexpected"] = "value"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected fields"):
        FrozenRunIndex.from_yaml(path)


def test_frozen_run_index_rejects_missing_fields(tmp_path: Path) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    path = _write_index(tmp_path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["frozen_contract"].pop("validation_set")
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="missing fields"):
        FrozenRunIndex.from_yaml(path)


def test_frozen_run_index_rejects_duplicate_yaml_keys(tmp_path: Path) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    path = _write_index(tmp_path)
    duplicate = path.read_text(encoding="utf-8") + "contract_sha256: duplicate\n"
    path.write_text(duplicate, encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate YAML key"):
        FrozenRunIndex.from_yaml(path)


def test_frozen_run_index_rejects_unhashable_yaml_keys(tmp_path: Path) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    path = tmp_path / "frozen_run_index.yaml"
    path.write_text("? [not, hashable]\n: value\n", encoding="utf-8")

    with pytest.raises(ValueError, match="hashable"):
        FrozenRunIndex.from_yaml(path)


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("schema_version", True, "schema_version"),
        ("schema_version", 1.0, "schema_version"),
        ("schema_version", 3, "schema_version"),
        ("schema_version", date(2026, 7, 12), "schema_version"),
        ("dataset_id", "other", "dataset_id"),
        ("validation_set", "Set01", "validation_set"),
        ("validation_block_seconds", True, "validation_block_seconds"),
        ("validation_block_seconds", 30, "validation_block_seconds"),
        ("authorized_test_sets", ["Set02", "Set04"], "authorized_test_sets"),
        (
            "authorized_test_sets",
            ["Set04", "Set02", "Set05"],
            "authorized_test_sets",
        ),
    ],
)
def test_frozen_run_index_rejects_protocol_identity_drift(
    tmp_path: Path,
    field_name: str,
    value: object,
    message: str,
) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    contract = _valid_contract()
    contract[field_name] = value
    path = _write_index(tmp_path, contract=contract)

    with pytest.raises(ValueError, match=message):
        FrozenRunIndex.from_yaml(path)


@pytest.mark.parametrize(
    ("field_path", "value", "message"),
    [
        (("input_sha256",), "A" * 64, "input_sha256"),
        (("input_sha256",), "1" * 63, "input_sha256"),
        (("sample_count",), True, "sample_count"),
        (("sample_count",), 0, "sample_count"),
        (("cluster_bootstrap", "iterations"), True, "iterations"),
        (("cluster_bootstrap", "iterations"), 9_999, "iterations"),
        (("cluster_bootstrap", "seed"), False, "seed"),
        (("cluster_bootstrap", "seed"), 1, "seed"),
    ],
)
def test_frozen_run_index_rejects_profile_contract_drift(
    tmp_path: Path,
    field_path: tuple[str, ...],
    value: object,
    message: str,
) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    contract = _valid_contract()
    profile = contract["profiles"]["full"]
    container = profile
    for key in field_path[:-1]:
        container = container[key]
    container[field_path[-1]] = value
    path = _write_index(tmp_path, contract=contract)

    with pytest.raises(ValueError, match=message):
        FrozenRunIndex.from_yaml(path)


@pytest.mark.parametrize(
    ("block_ids", "message"),
    [
        ([], "at least two"),
        (
            ["Set02:000000-000060", "Set03:000060-000120"],
            "ASCII digits",
        ),
        (
            ["Set03:000000-000059", "Set03:000060-000120"],
            "aligned 60 second blocks",
        ),
        (
            ["Set03:000001-000061", "Set03:000060-000120"],
            "aligned 60 second blocks",
        ),
        (
            ["Set03:000000-000060", "Set03:000000-000060"],
            "unique and sorted",
        ),
        (
            ["Set03:000060-000120", "Set03:000000-000060"],
            "unique and sorted",
        ),
    ],
)
def test_frozen_run_index_rejects_invalid_validation_blocks(
    tmp_path: Path,
    block_ids: list[str],
    message: str,
) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    contract = _valid_contract()
    contract["profiles"]["full"]["validation_block_ids"] = block_ids
    path = _write_index(tmp_path, contract=contract)

    with pytest.raises(ValueError, match=message):
        FrozenRunIndex.from_yaml(path)


def test_frozen_run_index_requires_shared_validation_blocks_across_profiles(
    tmp_path: Path,
) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    contract = _valid_contract()
    contract["profiles"]["full"]["validation_block_ids"] = [
        "Set03:000120-000180",
        "Set03:000180-000240",
    ]
    path = _write_index(tmp_path, contract=contract)

    with pytest.raises(ValueError, match="same validation_block_ids"):
        FrozenRunIndex.from_yaml(path)


def test_frozen_run_index_requires_at_least_two_validation_blocks(
    tmp_path: Path,
) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    contract = _valid_contract()
    for profile in contract["profiles"].values():
        profile["validation_block_ids"] = ["Set03:000000-000060"]
    path = _write_index(tmp_path, contract=contract)

    with pytest.raises(ValueError, match="at least two"):
        FrozenRunIndex.from_yaml(path)


def test_frozen_run_index_rejects_contract_hash_mismatch(tmp_path: Path) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    path = _write_index(tmp_path, contract_sha256="0" * 64)

    with pytest.raises(ValueError, match="contract_sha256 mismatch"):
        FrozenRunIndex.from_yaml(path)


def test_frozen_run_index_contract_hash_is_key_order_invariant(tmp_path: Path) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    contract = _valid_contract()
    contract["profiles"] = dict(reversed(list(contract["profiles"].items())))
    contract = dict(reversed(list(contract.items())))
    path = _write_index(tmp_path, contract=contract)

    index = FrozenRunIndex.from_yaml(path)

    assert index.contract_sha256 == canonical_hash(contract)


def test_frozen_run_index_authorizes_only_unchanged_test_contract(tmp_path: Path) -> None:
    from ops.evidence.frozen_run_index import (
        FrozenRunIndex,
        authorize_frozen_test_set,
    )

    path = _write_index(tmp_path)
    index = FrozenRunIndex.from_yaml(path)

    authorized = authorize_frozen_test_set(
        path,
        "Set02",
        expected_contract_sha256=index.contract_sha256,
        expected_source_hash=index.source_hash,
    )
    assert authorized.contract_sha256 == index.contract_sha256

    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed after loading"):
        authorize_frozen_test_set(
            path,
            "Set04",
            expected_contract_sha256=index.contract_sha256,
            expected_source_hash=index.source_hash,
        )


@pytest.mark.parametrize("set_id", ["Set01", "Set03", "Set06"])
def test_frozen_run_index_rejects_non_test_authorization(
    tmp_path: Path,
    set_id: str,
) -> None:
    from ops.evidence.frozen_run_index import (
        FrozenRunIndex,
        authorize_frozen_test_set,
    )

    path = _write_index(tmp_path)
    index = FrozenRunIndex.from_yaml(path)

    with pytest.raises(ValueError, match="not authorized"):
        authorize_frozen_test_set(
            path,
            set_id,
            expected_contract_sha256=index.contract_sha256,
            expected_source_hash=index.source_hash,
        )


def test_frozen_run_index_rejects_unicode_digits_in_block_ids(tmp_path: Path) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    contract = _valid_contract()
    unicode_block = [
        "Set03:٠٠٠٠٠٠-٠٠٠٠٦٠",
        "Set03:٠٠٠٠٦٠-٠٠٠١٢٠",
    ]
    for profile in contract["profiles"].values():
        profile["validation_block_ids"] = unicode_block
    path = _write_index(tmp_path, contract=contract)

    with pytest.raises(ValueError, match="ASCII digits"):
        FrozenRunIndex.from_yaml(path)


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("authorized_test_sets", "authorized_test_sets"),
        ("validation_block_ids", "validation_block_ids"),
    ],
)
def test_frozen_run_index_rejects_non_list_set_fields(
    tmp_path: Path,
    target: str,
    message: str,
) -> None:
    from ops.evidence.frozen_run_index import FrozenRunIndex

    contract = _valid_contract()
    if target == "authorized_test_sets":
        contract[target] = 42
    else:
        contract["profiles"]["full"][target] = 42
    path = _write_index(tmp_path, contract=contract)

    with pytest.raises(ValueError, match=message):
        FrozenRunIndex.from_yaml(path)


def test_frozen_authorization_requires_external_contract_anchor(tmp_path: Path) -> None:
    from ops.evidence.frozen_run_index import (
        FrozenRunIndex,
        authorize_frozen_test_set,
    )

    path = _write_index(tmp_path)
    loaded = FrozenRunIndex.from_yaml(path)

    with pytest.raises(ValueError, match="external contract anchor"):
        authorize_frozen_test_set(
            path,
            "Set02",
            expected_contract_sha256="f" * 64,
            expected_source_hash=loaded.source_hash,
        )


def test_frozen_profile_calibration_rejects_mutable_calibration() -> None:
    from ops.evidence.frozen_run_index import FrozenProfileCalibration

    with pytest.raises(ValueError, match="calibration must be IntervalCalibration"):
        FrozenProfileCalibration(
            calibration={},  # type: ignore[arg-type]
            validation_block_ids=_BLOCK_IDS,
            input_sha256="1" * 64,
            sample_count=1,
            cluster_bootstrap_iterations=10_000,
            cluster_bootstrap_seed=0,
        )


@pytest.mark.parametrize(
    "block_ids",
    [(["nested"],), (1, "Set03:000000-000060")],
)
def test_frozen_profile_calibration_rejects_non_string_block_elements(
    block_ids: tuple[object, ...],
) -> None:
    from domain.speed.interval_calibration import IntervalCalibration
    from ops.evidence.frozen_run_index import FrozenProfileCalibration

    with pytest.raises(ValueError, match="validation_block_ids"):
        FrozenProfileCalibration(
            calibration=IntervalCalibration(0.5, 1.5),
            validation_block_ids=block_ids,  # type: ignore[arg-type]
            input_sha256="1" * 64,
            sample_count=1,
            cluster_bootstrap_iterations=10_000,
            cluster_bootstrap_seed=0,
        )


def _write_index(
    tmp_path: Path,
    *,
    contract: dict[str, object] | None = None,
    contract_sha256: str | None = None,
) -> Path:
    frozen_contract = contract or _valid_contract()
    if contract_sha256 is None:
        try:
            contract_sha256 = canonical_hash(frozen_contract)
        except TypeError:
            contract_sha256 = "0" * 64
    payload = {
        "frozen_contract": frozen_contract,
        "contract_sha256": contract_sha256,
    }
    path = tmp_path / "frozen_run_index.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _valid_contract() -> dict[str, object]:
    profiles: dict[str, object] = {}
    for index, profile in enumerate(_PROFILES, start=1):
        profiles[profile] = {
            "calibration": {
                "p50_radius": 0.45 + index * 0.05,
                "p90_radius": 1.4 + index * 0.1,
            },
            "validation_block_ids": list(_BLOCK_IDS),
            "input_sha256": f"{index}" * 64,
            "sample_count": 20 * index,
            "cluster_bootstrap": {"iterations": 10_000, "seed": 0},
        }
    return {
        "schema_version": 1,
        "dataset_id": "utfpr",
        "validation_set": "Set03",
        "validation_block_seconds": 60,
        "authorized_test_sets": ["Set02", "Set04", "Set05"],
        "profiles": profiles,
    }

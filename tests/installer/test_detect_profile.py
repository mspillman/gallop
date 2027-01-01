"""Tests for the standalone Windows installer GPU-profile detector."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
DETECTOR_PATH = ROOT / "installer" / "windows" / "detect_profile.py"


def _load_detector() -> ModuleType:
    """Load the installer helper directly from its source path."""
    spec = importlib.util.spec_from_file_location(
        "gallop_installer_detect_profile", DETECTOR_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


DETECTOR = _load_detector()


def test_parse_nvidia_smi_formats_and_cuda_versions() -> None:
    """nvidia-smi query/header parsers handle multiple GPUs and missing fields."""
    query = (
        "NVIDIA GeForce RTX 2060, 595.71.05, 7.5\n"
        "NVIDIA GeForce RTX 4090, 595.71.05, 8.9\n"
        "\n"
    )
    devices = DETECTOR.parse_nvidia_smi_query_output(query)
    assert [device.name for device in devices] == [
        "NVIDIA GeForce RTX 2060",
        "NVIDIA GeForce RTX 4090",
    ]
    assert [device.compute_capability for device in devices] == [(7, 5), (8, 9)]
    assert DETECTOR.parse_nvidia_smi_driver_version(query) == "595.71.05"
    assert DETECTOR.parse_nvidia_smi_query_output("NVIDIA GPU, 550.1") == (
        DETECTOR.GpuDevice(name="NVIDIA GPU", compute_capability=None),
    )
    assert DETECTOR.parse_nvidia_smi_query_output("NVIDIA GPU, 550.1, bad") == (
        DETECTOR.GpuDevice(name="NVIDIA GPU", compute_capability=None),
    )
    assert DETECTOR.parse_nvidia_smi_driver_version("") is None
    assert DETECTOR.parse_cuda_version("CUDA Version: 13.2") == (13, 2)
    assert DETECTOR.parse_cuda_version("12.6") == (12, 6)
    assert DETECTOR.parse_cuda_version("Driver Version: 595.71") is None
    assert DETECTOR.parse_compute_capability("7.5") == (7, 5)
    assert DETECTOR.parse_compute_capability("7,5") == (7, 5)
    assert DETECTOR.parse_compute_capability("compute_75") is None


def test_parse_nvidia_smi_standard_output_extracts_header_and_gpu_rows() -> None:
    """Standard nvidia-smi output yields CUDA version and device names."""
    output = (
        "NVIDIA-SMI 595.71.05 Driver Version: 595.71.05 CUDA Version: 13.2\n"
        "|\n"
        "|   0  NVIDIA GeForce RTX 2060               WDDM  | 00000000:01:00.0  On |\n"
        "|   1  NVIDIA GeForce RTX 4090               WDDM  | 00000000:02:00.0  On |\n"
    )
    observation = DETECTOR.parse_nvidia_smi_standard_output(output)
    assert observation.cuda_driver_version == (13, 2)
    assert [device.name for device in observation.devices] == [
        "NVIDIA GeForce RTX 2060",
        "NVIDIA GeForce RTX 4090",
    ]


def test_nvidia_smi_candidates_include_system32_and_legacy_locations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The fallback executable lookup searches System32, NVSMI and PATH."""
    monkeypatch.setattr(DETECTOR.sys, "platform", "win32")
    monkeypatch.setattr(DETECTOR.shutil, "which", lambda _name: None)
    env = {
        "SystemRoot": str(tmp_path / "Windows"),
        "ProgramFiles": str(tmp_path / "Program Files"),
    }
    candidates = [str(path) for path in DETECTOR._nvidia_smi_candidates(env)]
    assert any(path.endswith("Windows/System32/nvidia-smi.exe") for path in candidates)
    assert any(
        path.endswith("Program Files/NVIDIA Corporation/NVSMI/nvidia-smi.exe")
        for path in candidates
    )


def test_detect_hardware_uses_first_provider_with_devices() -> None:
    """Detection tries probes in order, tolerates failures and returns devices."""
    calls: list[str] = []

    def empty() -> Any:
        """Return an empty observation."""
        calls.append("empty")
        return DETECTOR.ProbeObservation(source="empty")

    def broken() -> Any:
        """Raise like a failed native probe."""
        calls.append("broken")
        raise RuntimeError("probe failed")

    def good() -> Any:
        """Return a valid observation."""
        calls.append("good")
        return DETECTOR.ProbeObservation(
            devices=(DETECTOR.GpuDevice(name="NVIDIA GPU", compute_capability=(8, 6)),),
            cuda_driver_version=(13, 2),
            source="fake",
        )

    observation = DETECTOR.detect_hardware([empty, broken, good])
    assert calls == ["empty", "broken", "good"]
    assert observation.source == "fake"
    assert len(observation.devices) == 1
    assert any("broken" in note for note in observation.notes)
    no_devices = DETECTOR.detect_hardware([empty, broken])
    assert no_devices.devices == ()


def _observation(
    name: str,
    capability: tuple[int, int] | None,
    driver_cuda: tuple[int, int] | None,
    source: str = "test",
) -> Any:
    """Build a one-device observation for profile-selection tests."""
    return DETECTOR.ProbeObservation(
        devices=(DETECTOR.GpuDevice(name=name, compute_capability=capability),),
        driver_version="595.71.05",
        cuda_driver_version=driver_cuda,
        source=source,
    )


def test_select_profile_no_gpu_and_manual_fallback_cases() -> None:
    """Missing hardware falls back cleanly; incomplete probes require manual choice."""
    no_gpu = DETECTOR.select_profile(DETECTOR.ProbeObservation())
    assert no_gpu.profile.profile_id == "cpu"
    assert no_gpu.status == "ok"
    assert not no_gpu.needs_manual_override

    unknown_cc = DETECTOR.select_profile(
        _observation("NVIDIA GeForce GTX 1080", None, (13, 2))
    )
    assert unknown_cc.profile.profile_id == "cpu"
    assert unknown_cc.needs_manual_override

    too_old = DETECTOR.select_profile(
        _observation("NVIDIA GeForce GTX 780", (3, 5), (13, 2))
    )
    assert too_old.profile.profile_id == "cpu"
    assert too_old.needs_manual_override

    missing_driver = DETECTOR.select_profile(
        _observation("NVIDIA GeForce RTX 2060", (7, 5), None)
    )
    assert missing_driver.profile.profile_id == "cpu"
    assert missing_driver.needs_manual_override


def test_select_profile_legacy_gpu_uses_reference_profile() -> None:
    """Maxwell/Pascal GPUs receive Torch without Triton and the reference backend."""
    observation = _observation("NVIDIA GeForce GTX 1080", (6, 1), (13, 2))
    selection = DETECTOR.select_profile(observation)
    profile = selection.profile
    assert profile.profile_id == "gpu-legacy-reference-cu118"
    assert profile.torch_version == "2.6.0"
    assert profile.torch_index == "cu118"
    assert profile.triton_version is None
    assert profile.triton_windows_version is None
    assert profile.backend == "reference"
    assert selection.status == "ok"
    assert not selection.needs_manual_override

    old_driver = DETECTOR.select_profile(
        _observation("NVIDIA GeForce GTX 1080", (6, 1), (11, 4))
    )
    assert old_driver.profile.profile_id == "cpu"
    assert old_driver.needs_manual_override


@pytest.mark.parametrize(
    ("capability", "driver_cuda", "expected_profile"),
    [
        ((8, 6), (13, 2), "gpu-latest-cu132"),
        ((8, 9), (13, 1), "gpu-latest-cu126"),
        ((8, 0), (12, 6), "gpu-latest-cu126"),
        ((8, 9), (12, 4), "gpu-legacy-cu124"),
        ((8, 0), (12, 5), "gpu-legacy-cu124"),
        ((8, 0), (11, 8), "gpu-legacy-cu118"),
        ((9, 0), (11, 8), "gpu-legacy-cu118"),
        ((7, 5), (12, 6), "gpu-legacy-cu126"),
        ((7, 5), (12, 4), "gpu-legacy-cu124"),
        ((7, 5), (11, 8), "gpu-legacy-cu118"),
        ((7, 0), (12, 6), "gpu-legacy-cu126"),
        ((8, 0), (11, 7), "cpu"),
    ],
)
def test_select_profile_gpu_matrix(
    capability: tuple[int, int],
    driver_cuda: tuple[int, int],
    expected_profile: str,
) -> None:
    """Profile selection maps architecture and driver CUDA version to tested pins."""
    selection = DETECTOR.select_profile(
        _observation("NVIDIA GPU", capability, driver_cuda)
    )
    assert selection.profile.profile_id == expected_profile
    if expected_profile == "cpu":
        assert selection.needs_manual_override
    else:
        assert selection.status == "ok"


def test_select_profile_turing_latest_policy_is_validated_for_cuda132() -> None:
    """Turing defaults to the validated CUDA 13.2 stack and keeps CUDA 12.x conservative."""
    turing = _observation("NVIDIA GeForce RTX 2060", (7, 5), (13, 2))
    latest = DETECTOR.select_profile(turing)
    assert latest.profile.profile_id == "gpu-latest-cu132"
    assert latest.profile.torch_version == "2.16.0"
    assert latest.profile.triton_version == "3.9.0"
    conservative = DETECTOR.select_profile(turing, allow_latest_turing=False)
    assert conservative.profile.profile_id == "gpu-legacy-cu126"

    turing_126_driver = _observation("NVIDIA GeForce RTX 2060", (7, 5), (12, 6))
    assert (
        DETECTOR.select_profile(turing_126_driver).profile.profile_id
        == "gpu-legacy-cu126"
    )
    assert (
        DETECTOR.select_profile(
            turing_126_driver, allow_latest_turing=True
        ).profile.profile_id
        == "gpu-legacy-cu126"
    )
    volta = _observation("NVIDIA Tesla V100", (7, 0), (13, 2))
    assert DETECTOR.select_profile(volta).profile.profile_id == "gpu-latest-cu132"


def test_select_profile_uses_most_capable_device_and_keeps_details() -> None:
    """Multiple NVIDIA devices select the most capable one for the profile."""
    observation = DETECTOR.ProbeObservation(
        devices=(
            DETECTOR.GpuDevice("NVIDIA GeForce GTX 960", (5, 2)),
            DETECTOR.GpuDevice("NVIDIA GeForce RTX 4090", (8, 9)),
        ),
        driver_version="595.71.05",
        cuda_driver_version=(13, 2),
        source="test",
    )
    selection = DETECTOR.select_profile(observation)
    assert selection.profile.profile_id == "gpu-latest-cu132"
    assert selection.gpu is not None
    assert selection.gpu.name == "NVIDIA GeForce RTX 4090"


@pytest.mark.parametrize(
    ("profile_id", "expected_suffix"),
    [
        ("cpu", "cpu"),
        ("gpu-latest-cu132", "cu132"),
        ("gpu-latest-cu126", "cu126"),
        ("gpu-legacy-cu126", "cu126"),
        ("gpu-legacy-cu124", "cu124"),
        ("gpu-legacy-cu118", "cu118"),
        ("gpu-legacy-reference-cu118", "cu118"),
    ],
)
def test_profile_torch_requirement_matches_wheel_index(
    profile_id: str, expected_suffix: str
) -> None:
    """Each profile pins the local-version Torch wheel hosted on its index."""
    profile = DETECTOR.PROFILES[profile_id]
    assert (
        profile.torch_requirement == f"torch=={profile.torch_version}+{expected_suffix}"
    )


def test_selection_output_is_single_line_key_value_and_json() -> None:
    """Output serialisation is easy for Inno Setup to parse and preserves pins."""
    observation = _observation(
        "NVIDIA GeForce RTX 2060",
        (7, 5),
        (13, 2),
    )
    selection = DETECTOR.select_profile(observation)
    lines = DETECTOR.format_lines(selection).splitlines()
    parsed = dict(line.split("=", 1) for line in lines)
    assert parsed["profile"] == "gpu-latest-cu132"
    assert parsed["torch_version"] == "2.16.0"
    assert parsed["torch_index_url"] == "https://download.pytorch.org/whl/cu132"
    assert parsed["triton_version"] == "3.9.0"
    assert parsed["triton_windows_version"] == "3.9.0.post30"
    assert parsed["backend"] == "auto"
    assert parsed["compute_capability"] == "7.5"
    assert parsed["driver_cuda_version"] == "13.2"
    assert parsed["needs_manual_override"] == "false"
    payload = json.loads(DETECTOR.selection_json(selection))
    assert payload["profile"] == "gpu-latest-cu132"
    assert payload["profile_details"]["torch_version"] == "2.16.0"


def test_cli_main_supports_lines_json_conservative_and_output_file(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """The CLI emits the selected profile in the requested format and destination."""
    observation = _observation("NVIDIA GeForce RTX 4090", (8, 9), (13, 2))
    monkeypatch.setattr(DETECTOR, "detect_hardware", lambda: observation)
    assert DETECTOR.main(["--format", "lines"]) == 0
    output = capsys.readouterr().out
    assert "profile=gpu-latest-cu132" in output
    assert "triton_version=3.9.0" in output

    assert DETECTOR.main(["--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["profile"] == "gpu-latest-cu132"
    assert payload["triton_windows_version"] == "3.9.0.post30"

    turing = _observation("NVIDIA GeForce RTX 2060", (7, 5), (13, 2))
    monkeypatch.setattr(DETECTOR, "detect_hardware", lambda: turing)
    output_file = tmp_path / "detect.txt"
    assert DETECTOR.main(["--conservative-turing", "--output", str(output_file)]) == 0
    text = output_file.read_text(encoding="utf-8")
    assert "profile=gpu-legacy-cu126" in text
    assert capsys.readouterr().out == ""

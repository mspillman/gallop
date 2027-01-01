"""Tests for the standalone Windows runtime provisioner helper."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
WINDOWS_DIR = ROOT / "installer" / "windows"


def _load_module(name: str, path: Path) -> ModuleType:
    """Load an installer helper directly from its source path."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


DETECTOR = _load_module("detect_profile", WINDOWS_DIR / "detect_profile.py")
SETUP = _load_module("gallop_installer_setup_runtime", WINDOWS_DIR / "setup_runtime.py")


def _dummy_app(tmp_path: Path) -> Path:
    """Create a minimal app payload directory with required placeholder files."""
    app_dir = tmp_path / "GALLOP"
    (app_dir / "python").mkdir(parents=True)
    (app_dir / "python" / "python.exe").write_bytes(b"python")
    (app_dir / "uv.exe").write_bytes(b"uv")
    (app_dir / "wheel").mkdir()
    (app_dir / "wheel" / "gallop-0.2.0-py3-none-any.whl").write_bytes(b"wheel")
    return app_dir


def test_build_install_plan_explicit_profiles(tmp_path: Path) -> None:
    """Explicit profile selection resolves payload paths and package pins."""
    app_dir = _dummy_app(tmp_path)
    latest = SETUP.build_install_plan(
        app_dir,
        profile_name="gpu-latest-cu132",
        log_path=tmp_path / "install.log",
    )
    assert latest.profile.profile_id == "gpu-latest-cu132"
    assert latest.selection is None
    assert latest.env_dir == app_dir.resolve() / "env"
    assert latest.log_path == tmp_path / "install.log"
    command = SETUP.build_uv_install_command(
        latest, latest.env_dir / "Scripts" / "python.exe"
    )
    assert command[:4] == [
        str(latest.uv_executable),
        "pip",
        "install",
        "--no-config",
    ]
    assert "--python" in command
    assert "--no-sources" in command
    assert "https://pypi.org/simple" in command
    assert "https://download.pytorch.org/whl/cu132" in command
    assert command.index("https://pypi.org/simple") < command.index(
        "https://download.pytorch.org/whl/cu132"
    )
    assert "--index-strategy" in command
    assert "unsafe-first-match" in command
    assert "torch==2.16.0+cu132" in command
    assert "triton-windows==3.9.0.post30" in command
    assert f"msvc-runtime=={SETUP.MSVC_RUNTIME_VERSION}" in command
    assert str(latest.wheel_path) in command

    reference = SETUP.build_install_plan(
        app_dir, profile_name="gpu-legacy-reference-cu118"
    )
    assert reference.profile.triton_version is None
    assert reference.profile.triton_windows_version is None
    assert reference.profile.backend == "reference"
    reference_command = SETUP.build_uv_install_command(
        reference, reference.env_dir / "Scripts" / "python.exe"
    )
    assert "torch==2.6.0+cu118" in reference_command
    assert not any(part.startswith("triton") for part in reference_command)

    cpu = SETUP.build_install_plan(app_dir, profile_name="cpu")
    assert cpu.profile.torch_index_url == "https://download.pytorch.org/whl/cpu"
    cpu_command = SETUP.build_uv_install_command(
        cpu, cpu.env_dir / "Scripts" / "python.exe"
    )
    assert "torch==2.16.0+cpu" in cpu_command
    assert not any(part.startswith("triton") for part in cpu_command)


def test_resolve_profile_auto_uses_detector_and_rejects_manual_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatic selection uses detector output and surfaces manual fallbacks."""
    observation = DETECTOR.ProbeObservation(
        devices=(DETECTOR.GpuDevice("NVIDIA GeForce RTX 2060", (7, 5)),),
        driver_version="595.71.05",
        cuda_driver_version=(13, 2),
        source="test",
    )
    monkeypatch.setattr(SETUP.detect_profile, "detect_hardware", lambda: observation)
    profile, selection = SETUP.resolve_profile("auto")
    assert profile.profile_id == "gpu-latest-cu132"
    assert selection is not None
    assert selection.gpu is not None
    assert selection.gpu.name == "NVIDIA GeForce RTX 2060"

    conservative, _selection = SETUP.resolve_profile("auto", conservative_turing=True)
    assert conservative.profile_id == "gpu-legacy-cu126"

    manual = DETECTOR.ProbeObservation(
        devices=(DETECTOR.GpuDevice("NVIDIA GPU", None),), source="test"
    )
    monkeypatch.setattr(SETUP.detect_profile, "detect_hardware", lambda: manual)
    with pytest.raises(RuntimeError, match="compute capability"):
        SETUP.resolve_profile("auto")


def test_resolve_profile_rejects_unknown_profile() -> None:
    """Unknown explicit profile ids fail with the available choices."""
    with pytest.raises(ValueError, match="unknown profile"):
        SETUP.resolve_profile("does-not-exist")


def test_find_wheel_requires_exactly_one_wheel(tmp_path: Path) -> None:
    """The payload must contain exactly one GALLOP wheel."""
    empty_app = tmp_path / "empty"
    (empty_app / "wheel").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="no GALLOP wheel"):
        SETUP.find_wheel(empty_app)
    (empty_app / "wheel" / "gallop-1.0.0-py3-none-any.whl").write_bytes(b"one")
    (empty_app / "wheel" / "gallop-2.0.0-py3-none-any.whl").write_bytes(b"two")
    with pytest.raises(RuntimeError, match="expected one GALLOP wheel"):
        SETUP.find_wheel(empty_app)


def test_uv_environment_sets_resilient_download_settings() -> None:
    """uv receives sanitized config, deterministic cache and resilient network settings."""
    environment = SETUP.uv_environment(
        {
            "PATH": "C:\\Windows",
            "LOCALAPPDATA": "/tmp/localappdata",
            "UV_HTTP_TIMEOUT": "1",
            "UV_INDEX": "https://evil.example/simple",
            "UV_EXTRA_INDEX_URL": "https://evil.example/simple",
            "UV_OFFLINE": "1",
            "UV_CACHE_DIR": "/tmp/elsewhere",
        }
    )
    assert environment["PATH"] == "C:\\Windows"
    assert environment["UV_HTTP_TIMEOUT"] == "900"
    assert environment["UV_HTTP_CONNECT_TIMEOUT"] == "60"
    assert environment["UV_HTTP_RETRIES"] == "5"
    assert environment["UV_CONCURRENT_DOWNLOADS"] == "3"
    assert environment["UV_NO_PROGRESS"] == "1"
    assert environment["UV_CACHE_DIR"] == "/tmp/localappdata/uv/cache"
    assert "UV_INDEX" not in environment
    assert "UV_EXTRA_INDEX_URL" not in environment
    assert "UV_OFFLINE" not in environment


def test_install_runtime_retries_failed_download_and_writes_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient uv timeout is retried without recreating the environment."""
    app_dir = _dummy_app(tmp_path)
    plan = SETUP.build_install_plan(
        app_dir,
        profile_name="cpu",
        log_path=tmp_path / "install.log",
    )
    calls: list[tuple[list[str], dict[str, str] | None]] = []
    verifications: list[list[str]] = []
    sleeps: list[float] = []
    install_attempts = 0

    def fake_run_logged(
        command: Any,
        *,
        log_path: Path,
        cwd: Path | None = None,
        env: Any = None,
        on_line: Any = None,
        timeout: float | None = None,
    ) -> None:
        """Simulate one transient dependency download timeout."""
        nonlocal install_attempts
        del log_path, cwd, on_line, timeout
        command_list = list(command)
        if "--help" in command_list:
            verifications.append(command_list)
            return
        calls.append((command_list, env))
        if len(calls) == 1:
            staging = Path(command_list[command_list.index("--python") + 2])
            (staging / "Scripts").mkdir(parents=True, exist_ok=True)
            (staging / "Scripts" / "msvcp140_atomic_wait.dll").write_bytes(b"dll")
            (staging / "Scripts" / "vcruntime140_threads.dll").write_bytes(b"dll")
            return
        install_attempts += 1
        if install_attempts == 1:
            raise RuntimeError("simulated download timeout")

    def fake_sleep(seconds: float) -> None:
        """Record retry backoff without actually sleeping."""
        sleeps.append(seconds)

    monkeypatch.setattr(SETUP, "_run_logged", fake_run_logged)
    monkeypatch.setattr(SETUP.time, "sleep", fake_sleep)
    SETUP.install_runtime(plan, attempts=3, retry_delay_seconds=2.0)

    assert [command[1] for command, _env in calls] == ["venv", "pip", "pip"]
    assert "--relocatable" in calls[0][0]
    assert len(verifications) == 1
    assert verifications[0][0].endswith(("gallop-ui.exe", "gallop-ui"))
    assert verifications[0][1] == "--help"
    assert sleeps == [2.0]
    assert calls[0][1] == calls[1][1]
    assert calls[1][1] is not None
    assert calls[1][1]["UV_HTTP_TIMEOUT"] == "900"
    assert (app_dir / "env").is_dir()
    assert not (app_dir / "env.new").exists()
    assert not (app_dir / "env.old").exists()
    assert (app_dir / "python" / "vcruntime140_threads.dll").is_file()
    assert (app_dir / "python" / "msvcp140_atomic_wait.dll").is_file()
    manifest = json.loads((app_dir / "runtime.json").read_text(encoding="utf-8"))
    assert manifest["profile_id"] == "cpu"
    assert manifest["uv_http_timeout"] == "900"
    log_text = plan.log_path.read_text(encoding="utf-8")
    assert "uv_http_timeout=900" in log_text
    assert "install_attempts=3" in log_text
    assert "env_relocatable=True" in log_text
    assert "vc_runtime_dlls_copied=2" in log_text
    assert "dependency install attempt 1/3" in log_text
    assert "simulated download timeout" in log_text
    assert "retrying after 2 seconds" in log_text
    assert "installation completed successfully" in log_text
    progress_text = SETUP.progress_path_for(plan.log_path).read_text(encoding="utf-8")
    assert "status=success" in progress_text
    assert "phase=complete" in progress_text
    assert "percent=100" in progress_text
    assert "attempt=2" in progress_text
    assert "max_attempts=3" in progress_text


def test_copy_msvc_runtime_dlls_into_bundled_python_directory(tmp_path: Path) -> None:
    """App-local VC runtime DLLs are copied into the process application dir."""
    env_dir = tmp_path / "env"
    scripts = env_dir / "Scripts"
    bundled_python = tmp_path / "GALLOP" / "python"
    scripts.mkdir(parents=True)
    bundled_python.mkdir(parents=True)
    (scripts / "msvcp140_atomic_wait.dll").write_bytes(b"atomic-wait")
    (scripts / "vcruntime140_threads.dll").write_bytes(b"threads")
    (scripts / "vcruntime140.dll").write_bytes(b"vcruntime")
    (bundled_python / "vcruntime140.dll").write_bytes(b"vcruntime")
    log_path = tmp_path / "install.log"

    copied = SETUP.copy_msvc_runtime_dlls(env_dir, bundled_python, log_path)

    assert copied == ["msvcp140_atomic_wait.dll", "vcruntime140_threads.dll"]
    assert (bundled_python / "msvcp140_atomic_wait.dll").read_bytes() == b"atomic-wait"
    assert (bundled_python / "vcruntime140_threads.dll").read_bytes() == b"threads"
    log_text = log_path.read_text(encoding="utf-8")
    assert (
        "copied VC runtime DLL into bundled Python directory: vcruntime140_threads.dll"
        in log_text
    )


def test_copy_msvc_runtime_dlls_updates_changed_existing_file(tmp_path: Path) -> None:
    """A different existing runtime DLL is overwritten from the pinned wheel."""
    env_dir = tmp_path / "env"
    scripts = env_dir / "Scripts"
    bundled_python = tmp_path / "GALLOP" / "python"
    scripts.mkdir(parents=True)
    bundled_python.mkdir(parents=True)
    (scripts / "msvcp140.dll").write_bytes(b"new-version")
    (bundled_python / "msvcp140.dll").write_bytes(b"old-version")
    (scripts / "vcruntime140.dll").write_bytes(b"new-vcruntime")
    (bundled_python / "vcruntime140.dll").write_bytes(b"python-vcruntime")
    copied = SETUP.copy_msvc_runtime_dlls(env_dir, bundled_python)
    assert copied == ["msvcp140.dll"]
    assert (bundled_python / "msvcp140.dll").read_bytes() == b"new-version"
    assert (bundled_python / "vcruntime140.dll").read_bytes() == b"python-vcruntime"


def test_activate_environment_restores_old_environment_on_swap_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed staging rename restores the previous working environment."""
    final_env = tmp_path / "env"
    staging_env = tmp_path / "env.new"
    backup_env = tmp_path / "env.old"
    final_env.mkdir()
    staging_env.mkdir()
    (final_env / "old.txt").write_text("old", encoding="utf-8")
    (staging_env / "new.txt").write_text("new", encoding="utf-8")
    original_replace = SETUP.os.replace

    def fail_staging_rename(source: Any, target: Any) -> None:
        """Fail only the rename of the staging environment into place."""
        if Path(source) == staging_env and Path(target) == final_env:
            raise OSError("simulated lock")
        original_replace(source, target)

    monkeypatch.setattr(SETUP.os, "replace", fail_staging_rename)
    with pytest.raises(RuntimeError, match="still running"):
        SETUP.activate_environment(final_env, staging_env, backup_env)
    assert (final_env / "old.txt").read_text(encoding="utf-8") == "old"
    assert staging_env.is_dir()
    assert not backup_env.exists()


def test_run_logged_streams_lines_and_reports_failure_tail(tmp_path: Path) -> None:
    """Streamed commands forward lines live and include the failure tail."""
    log_path = tmp_path / "install.log"
    seen: list[str] = []

    def collect(line: str) -> None:
        """Record a streamed line."""
        seen.append(line)

    SETUP._run_logged(
        [
            sys.executable,
            "-c",
            "print('Resolved 2 packages'); print('Downloaded torch')",
        ],
        log_path=log_path,
        on_line=collect,
    )
    assert seen == ["Resolved 2 packages", "Downloaded torch"]
    with pytest.raises(RuntimeError, match="error: boom") as exc_info:
        SETUP._run_logged(
            [sys.executable, "-c", "print('error: boom'); raise SystemExit(3)"],
            log_path=log_path,
            on_line=collect,
        )
    assert "exit code 3" in str(exc_info.value)
    log_text = log_path.read_text(encoding="utf-8")
    assert "error: boom" in log_text


def test_progress_reporter_writes_sanitized_fields(tmp_path: Path) -> None:
    """Progress updates are written as atomic single-line key/value fields."""
    progress_path = tmp_path / "logs" / "progress.txt"
    reporter = SETUP.ProgressReporter(progress_path)
    reporter.update(
        status="running",
        phase="downloading",
        percent=42,
        message="Downloading torch\nplease wait",
        attempt=2,
        max_attempts=4,
        error="none\r\n",
    )
    lines = dict(
        line.split("=", 1)
        for line in progress_path.read_text(encoding="utf-8").splitlines()
    )
    assert lines["status"] == "running"
    assert lines["phase"] == "downloading"
    assert lines["percent"] == "42"
    assert lines["message"] == "Downloading torch please wait"
    assert lines["attempt"] == "2"
    assert lines["max_attempts"] == "4"
    assert lines["error"] == "none"
    assert lines["pid"].isdigit()
    assert not progress_path.with_name("progress.txt.tmp").exists()
    reporter.update(percent=150)
    assert reporter.percent == 100


def test_uv_progress_handler_maps_streamed_lines(tmp_path: Path) -> None:
    """Streamed uv output updates phase labels, percent and error details."""
    reporter = SETUP.ProgressReporter(tmp_path / "progress.txt")
    handler = SETUP.UvProgressHandler(reporter)
    handler.handle_line("\x1b[32mResolved 81 packages in 1.2s\x1b[0m")
    assert reporter.phase == "resolving"
    assert reporter.percent == 12
    handler.handle_line("Downloading nvidia-cublas (371.0MiB)")
    assert reporter.phase == "downloading"
    assert reporter.percent == 15
    assert "nvidia-cublas" in reporter.message
    handler.handle_line("Downloaded nvidia-cublas")
    assert reporter.percent == 18
    assert "1 packages" in reporter.message
    handler.handle_line("Installing 81 packages")
    assert reporter.phase == "installing"
    assert reporter.percent == 80
    handler.handle_line("Installed 81 packages in 4s")
    assert reporter.percent == 95
    handler.handle_line("error: Failed to download nvidia-cublas")
    assert "Failed to download" in reporter.message
    assert "Failed to download" in reporter.error


def test_activate_environment_refuses_to_overwrite_existing_backup(
    tmp_path: Path,
) -> None:
    """A leftover backup is preserved instead of being silently deleted."""
    final_env = tmp_path / "env"
    staging_env = tmp_path / "env.new"
    backup_env = tmp_path / "env.old"
    final_env.mkdir()
    staging_env.mkdir()
    backup_env.mkdir()
    (backup_env / "old.txt").write_text("only working copy", encoding="utf-8")
    with pytest.raises(RuntimeError, match="previous runtime backup"):
        SETUP.activate_environment(final_env, staging_env, backup_env)
    assert (backup_env / "old.txt").read_text(encoding="utf-8") == "only working copy"
    assert final_env.is_dir()
    assert staging_env.is_dir()


def test_install_runtime_reports_failed_rollback_and_preserves_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A locked new environment cannot silently destroy the previous environment."""
    app_dir = _dummy_app(tmp_path)
    existing_env = app_dir / "env"
    existing_env.mkdir()
    (existing_env / "keep.txt").write_text("old environment", encoding="utf-8")
    plan = SETUP.build_install_plan(
        app_dir,
        profile_name="cpu",
        log_path=tmp_path / "install.log",
    )

    def fake_run_logged(
        command: Any,
        *,
        log_path: Path,
        cwd: Path | None = None,
        env: Any = None,
        on_line: Any = None,
        timeout: float | None = None,
    ) -> None:
        """Create staging and fail launcher verification."""
        del log_path, cwd, env, on_line, timeout
        command_list = list(command)
        if "venv" in command_list:
            staging = Path(command_list[command_list.index("--python") + 2])
            staging.mkdir(parents=True, exist_ok=True)
            return
        if "--help" in command_list:
            raise RuntimeError("uv trampoline failed")

    real_replace = SETUP.os.replace

    def fail_rollback_rename(source: Any, target: Any) -> None:
        """Block only the rollback rename from env to env.new."""
        if Path(source) == app_dir / "env" and Path(target) == app_dir / "env.new":
            raise OSError("simulated open file handle")
        real_replace(source, target)

    monkeypatch.setattr(SETUP, "_run_logged", fake_run_logged)
    monkeypatch.setattr(SETUP.os, "replace", fail_rollback_rename)
    with pytest.raises(RuntimeError, match="rollback failed") as exc_info:
        SETUP.install_runtime(plan, attempts=1, retry_delay_seconds=0.0)
    assert "previous environment preserved at" in str(exc_info.value)
    assert (app_dir / "env.old" / "keep.txt").read_text(
        encoding="utf-8"
    ) == "old environment"
    assert (app_dir / "env").is_dir()
    assert not (app_dir / "runtime.json").exists()
    progress_text = SETUP.progress_path_for(plan.log_path).read_text(encoding="utf-8")
    assert "rollback failed" in progress_text
    assert "previous environment preserved at" in progress_text


def test_run_logged_timeout_kills_and_reports(tmp_path: Path) -> None:
    """A hanging command is killed and reported as a timeout."""
    log_path = tmp_path / "install.log"
    with pytest.raises(RuntimeError, match="timed out after"):
        SETUP._run_logged(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            log_path=log_path,
            timeout=0.1,
        )


def test_progress_reporter_write_failure_does_not_raise(tmp_path: Path) -> None:
    """Progress is display-only and must not abort a package install."""
    blocked_path = tmp_path / "blocked-progress"
    blocked_path.mkdir()
    reporter = SETUP.ProgressReporter(blocked_path)
    reporter.update(status="running", phase="downloading", percent=50)
    assert reporter.phase == "downloading"


def test_install_runtime_rolls_back_when_console_script_verification_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken final console-script trampoline restores the previous environment."""
    app_dir = _dummy_app(tmp_path)
    existing_env = app_dir / "env"
    existing_env.mkdir()
    (existing_env / "keep.txt").write_text("old environment", encoding="utf-8")
    plan = SETUP.build_install_plan(
        app_dir,
        profile_name="cpu",
        log_path=tmp_path / "install.log",
    )

    def fake_run_logged(
        command: Any,
        *,
        log_path: Path,
        cwd: Path | None = None,
        env: Any = None,
        on_line: Any = None,
        timeout: float | None = None,
    ) -> None:
        """Create staging, allow the package install, then fail launcher verification."""
        del log_path, cwd, env, on_line, timeout
        command_list = list(command)
        if "venv" in command_list:
            staging = Path(command_list[command_list.index("--python") + 2])
            staging.mkdir(parents=True, exist_ok=True)
            return
        if "--help" in command_list:
            raise RuntimeError("uv trampoline failed to canonicalize script path")

    monkeypatch.setattr(SETUP, "_run_logged", fake_run_logged)
    with pytest.raises(RuntimeError, match="uv trampoline failed"):
        SETUP.install_runtime(plan, attempts=1, retry_delay_seconds=0.0)
    assert (existing_env / "keep.txt").read_text(encoding="utf-8") == "old environment"
    assert not (app_dir / "env.new").exists()
    assert not (app_dir / "env.old").exists()
    assert not (app_dir / "runtime.json").exists()
    progress_text = SETUP.progress_path_for(plan.log_path).read_text(encoding="utf-8")
    assert "status=error" in progress_text
    assert "phase=failed" in progress_text
    assert "runtime verification failed" in plan.log_path.read_text(encoding="utf-8")


def test_install_runtime_reports_error_progress_after_exhausting_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final failure leaves the old environment usable and reports error progress."""
    app_dir = _dummy_app(tmp_path)
    existing_env = app_dir / "env"
    existing_env.mkdir()
    (existing_env / "keep.txt").write_text("old environment", encoding="utf-8")
    plan = SETUP.build_install_plan(
        app_dir,
        profile_name="cpu",
        log_path=tmp_path / "install.log",
    )

    def always_fail(
        command: Any,
        *,
        log_path: Path,
        cwd: Path | None = None,
        env: Any = None,
        on_line: Any = None,
        timeout: float | None = None,
    ) -> None:
        """Fail every dependency install attempt."""
        del log_path, cwd, env, on_line, timeout
        if "venv" in command:
            staging = Path(command[command.index("--python") + 2])
            staging.mkdir(parents=True, exist_ok=True)
            return
        if "pip" in command:
            raise RuntimeError("network still failing")

    monkeypatch.setattr(SETUP, "_run_logged", always_fail)
    monkeypatch.setattr(SETUP.time, "sleep", lambda _seconds: None)
    with pytest.raises(RuntimeError, match="network still failing"):
        SETUP.install_runtime(plan, attempts=2, retry_delay_seconds=0.0)
    progress_text = SETUP.progress_path_for(plan.log_path).read_text(encoding="utf-8")
    assert "status=error" in progress_text
    assert "phase=failed" in progress_text
    assert "network still failing" in progress_text
    assert "attempt=2" in progress_text
    assert (existing_env / "keep.txt").read_text(encoding="utf-8") == "old environment"
    assert not (app_dir / "env.new").exists()
    assert not (app_dir / "runtime.json").exists()


def test_dry_run_cli_outputs_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The dry-run CLI prints a JSON plan without creating an environment."""
    app_dir = _dummy_app(tmp_path)
    log_path = tmp_path / "dry-run.log"
    assert (
        SETUP.main(
            [
                "--app-dir",
                str(app_dir),
                "--profile",
                "cpu",
                "--log",
                str(log_path),
                "--dry-run",
            ]
        )
        == 0
    )
    payload: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert payload["profile"] == "cpu"
    assert payload["torch_version"] == "2.16.0"
    assert payload["triton_windows_version"] is None
    assert payload["log_path"] == str(log_path)
    assert not (app_dir / "env").exists()
    assert not SETUP.progress_path_for(log_path).exists()

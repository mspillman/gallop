"""Provision the private GALLOP Python environment from a Windows installer.

The installer unpacks a standalone Python runtime, ``uv.exe``, the installer
helper scripts and a GALLOP wheel into the app directory. This script runs with
that bundled Python, resolves the selected hardware profile, creates the
private environment and downloads/installs the exact pinned Torch, Triton and
GALLOP packages from the configured indexes.

Output is streamed line-by-line to ``install.log`` and summarised atomically in
``progress.txt`` beside the log so the Inno Setup progress window can show live
status and logs. The script is standard-library-only and Windows-oriented; the
profile selection, command construction and progress parsing are unit-tested
independently.
"""

from __future__ import annotations

import argparse
import filecmp
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import detect_profile

logger = logging.getLogger(__name__)

# uv's defaults are tuned for normal package downloads; the CUDA wheels are
# several hundred MiB each and pypi.nvidia.com can be slow or intermittently
# stall on consumer connections. Use a generous timeout, bounded retries and
# lower concurrency, then retry the whole install command so already-cached
# downloads are reused across attempts.
UV_HTTP_TIMEOUT_SECONDS = 900
UV_HTTP_CONNECT_TIMEOUT_SECONDS = 60
UV_HTTP_RETRIES = 5
UV_CONCURRENT_DOWNLOADS = 3
INSTALL_ATTEMPTS = 4
INSTALL_RETRY_DELAY_SECONDS = 10
# App-local Microsoft Visual C++ runtime DLLs. PyTorch 2.16 Windows binaries
# link against msvcp140_atomic_wait.dll, which older/incomplete system VC++
# redistributables do not provide; this package installs the matching DLLs into
# the private environment without requiring system-wide elevation.
MSVC_RUNTIME_VERSION = "14.51.36231"
MSVC_RUNTIME_DLLS = (
    "concrt140.dll",
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "msvcp140_atomic_wait.dll",
    "msvcp140_codecvt_ids.dll",
    "vcamp140.dll",
    "vccorlib140.dll",
    "vcomp140.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "vcruntime140_threads.dll",
)
VERIFY_TIMEOUT_SECONDS = 600

PROGRESS_FILENAME = "progress.txt"
_UV_BLOCKED_ENV = frozenset(
    {
        "UV_INDEX",
        "UV_DEFAULT_INDEX",
        "UV_INDEX_URL",
        "UV_EXTRA_INDEX_URL",
        "UV_FIND_LINKS",
        "UV_NO_INDEX",
        "UV_CONFIG_FILE",
        "UV_NO_CONFIG",
        "UV_NO_CACHE",
        "UV_OFFLINE",
        "UV_NO_BINARY",
        "UV_NO_BINARY_PACKAGE",
        "UV_NO_BUILD_PACKAGE",
        "UV_NO_SOURCES_PACKAGE",
        "UV_NO_EDITABLE",
        "UV_PYTHON_PREFERENCE",
        "UV_MANAGED_PYTHON",
    }
)
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_RESOLVED_PATTERN = re.compile(r"^Resolved\s+(\d+)\s+packages?")
_DOWNLOADING_PATTERN = re.compile(r"^Downloading\s+(.+)$")
_DOWNLOADED_PATTERN = re.compile(r"^Downloaded\s+(.+)$")
_INSTALLING_PATTERN = re.compile(r"^(?:Installing|Prepared)\b")
_INSTALLED_PATTERN = re.compile(r"^Installed\s+(\d+)\s+packages?")


@dataclass(frozen=True)
class InstallPlan:
    """Resolved inputs for one managed runtime installation."""

    app_dir: Path
    env_dir: Path
    python_executable: Path
    uv_executable: Path
    wheel_path: Path
    profile: detect_profile.InstallProfile
    selection: detect_profile.ProfileSelection | None
    log_path: Path


class ProgressReporter:
    """Atomically write simple key=value progress status for the installer UI."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.status = "running"
        self.phase = "starting"
        self.percent = 0
        self.message = ""
        self.attempt = 0
        self.max_attempts = INSTALL_ATTEMPTS
        self.error = ""

    def update(
        self,
        *,
        status: str | None = None,
        phase: str | None = None,
        percent: int | None = None,
        message: str | None = None,
        attempt: int | None = None,
        max_attempts: int | None = None,
        error: str | None = None,
    ) -> None:
        """Update selected fields and atomically rewrite the progress file."""
        if status is not None:
            self.status = status
        if phase is not None:
            self.phase = phase
        if percent is not None:
            self.percent = max(0, min(100, int(percent)))
        if message is not None:
            self.message = message
        if attempt is not None:
            self.attempt = attempt
        if max_attempts is not None:
            self.max_attempts = max_attempts
        if error is not None:
            self.error = error
        payload = "\n".join(
            [
                f"status={_progress_value(self.status)}",
                f"phase={_progress_value(self.phase)}",
                f"percent={self.percent}",
                f"message={_progress_value(self.message)}",
                f"attempt={self.attempt}",
                f"max_attempts={self.max_attempts}",
                f"error={_progress_value(self.error)}",
                f"pid={os.getpid()}",
            ]
        )
        temp_path = self.path.with_name(self.path.name + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp_path.write_text(payload + "\n", encoding="utf-8")
            try:
                os.replace(temp_path, self.path)
            except OSError:
                # Inno Setup may briefly hold the file open while polling; fall
                # back to a direct write so progress still reaches the UI.
                self.path.write_text(payload + "\n", encoding="utf-8")
        except OSError:
            # Progress is display-only; a transient write failure must not abort
            # a healthy package installation.
            pass
        finally:
            try:
                temp_path.unlink()
            except OSError:
                pass


def _progress_value(value: object) -> str:
    """Normalise a progress field to one sanitized line."""
    return " ".join(str(value).splitlines()).strip()


def progress_path_for(log_path: Path) -> Path:
    """Return the progress file path paired with an installer log path."""
    return log_path.with_name(PROGRESS_FILENAME)


class UvProgressHandler:
    """Translate streamed uv output lines into update events for the UI."""

    def __init__(self, reporter: ProgressReporter) -> None:
        self.reporter = reporter
        self.downloaded_count = 0

    def handle_line(self, line: str) -> None:
        """Update the reporter when a streamed uv line marks a phase change."""
        clean = _ANSI_ESCAPE.sub("", line).strip()
        if not clean:
            return
        if _RESOLVED_PATTERN.match(clean):
            self.reporter.update(
                status="running",
                phase="resolving",
                percent=max(self.reporter.percent, 12),
                message=clean,
                error="",
            )
            return
        if _DOWNLOADING_PATTERN.match(clean):
            self.reporter.update(
                status="running",
                phase="downloading",
                percent=max(self.reporter.percent, 15),
                message=clean,
                error="",
            )
            return
        downloaded_match = _DOWNLOADED_PATTERN.match(clean)
        if downloaded_match is not None:
            self.downloaded_count += 1
            self.reporter.update(
                status="running",
                phase="downloading",
                percent=min(
                    75, max(self.reporter.percent, 15 + self.downloaded_count * 3)
                ),
                message=f"Downloaded {downloaded_match.group(1).strip()} ({self.downloaded_count} packages)",
                error="",
            )
            return
        if _INSTALLING_PATTERN.match(clean):
            self.reporter.update(
                status="running",
                phase="installing",
                percent=max(self.reporter.percent, 80),
                message=clean,
                error="",
            )
            return
        if _INSTALLED_PATTERN.match(clean):
            self.reporter.update(
                status="running",
                phase="installing",
                percent=max(self.reporter.percent, 95),
                message=clean,
                error="",
            )
            return
        if clean.lower().startswith(("error:", "failed:", "fatal:")):
            self.reporter.update(
                status="running",
                phase=self.reporter.phase,
                message=clean[:200],
                error=clean[:500],
            )


def resolve_profile(
    profile_name: str,
    *,
    conservative_turing: bool = False,
) -> tuple[detect_profile.InstallProfile, detect_profile.ProfileSelection | None]:
    """Resolve ``auto`` through hardware detection or look up an explicit profile."""
    if profile_name == "auto":
        observation = detect_profile.detect_hardware()
        selection = detect_profile.select_profile(
            observation,
            allow_latest_turing=not conservative_turing,
        )
        if selection.needs_manual_override:
            raise RuntimeError(selection.reason)
        return selection.profile, selection
    try:
        return detect_profile.PROFILES[profile_name], None
    except KeyError as exc:
        choices = ", ".join(sorted(detect_profile.PROFILES))
        raise ValueError(
            f"unknown profile {profile_name!r}; choose auto or one of: {choices}"
        ) from exc


def find_wheel(app_dir: Path) -> Path:
    """Locate the single bundled GALLOP wheel under the app payload."""
    wheel_dir = app_dir / "wheel"
    wheels = sorted(wheel_dir.glob("gallop-*.whl"))
    if not wheels:
        raise FileNotFoundError(f"no GALLOP wheel found under {wheel_dir}")
    if len(wheels) > 1:
        raise RuntimeError(
            f"expected one GALLOP wheel under {wheel_dir}, found {len(wheels)}"
        )
    return wheels[0]


def environment_python(env_dir: Path) -> Path:
    """Return the environment interpreter path for the current platform."""
    if os.name == "nt":
        return env_dir / "Scripts" / "python.exe"
    return env_dir / "bin" / "python"


def environment_script(env_dir: Path, name: str) -> Path:
    """Return an installed console-script path for the current platform."""
    if os.name == "nt":
        return env_dir / "Scripts" / f"{name}.exe"
    return env_dir / "bin" / name


def build_install_plan(
    app_dir: Path,
    *,
    profile_name: str = "auto",
    conservative_turing: bool = False,
    log_path: Path | None = None,
) -> InstallPlan:
    """Resolve files, profile and log path without executing any commands."""
    resolved_app = app_dir.resolve()
    profile, selection = resolve_profile(
        profile_name,
        conservative_turing=conservative_turing,
    )
    env_dir = resolved_app / "env"
    return InstallPlan(
        app_dir=resolved_app,
        env_dir=env_dir,
        python_executable=resolved_app / "python" / "python.exe",
        uv_executable=resolved_app / "uv.exe",
        wheel_path=find_wheel(resolved_app),
        profile=profile,
        selection=selection,
        log_path=log_path or resolved_app / "logs" / "install.log",
    )


def build_uv_install_command(
    plan: InstallPlan,
    env_python: Path,
) -> list[str]:
    """Build the exact ``uv pip install`` command for a resolved plan.

    PyPI is listed before the PyTorch wheel index with ``unsafe-first-match``:
    the exact local-version Torch pin (for example ``2.16.0+cu132``) is only on
    the PyTorch index, while CUDA dependencies are available from PyPI's CDN
    (``files.pythonhosted.org``). This avoids routing multi-hundred-MiB CUDA
    wheels through the PyTorch index's ``pypi.nvidia.com`` links.
    """
    profile = plan.profile
    command = [
        str(plan.uv_executable),
        "pip",
        "install",
        "--no-config",
        "--python",
        str(env_python),
        "--no-sources",
        "--index",
        "https://pypi.org/simple",
        "--index",
        profile.torch_index_url,
        "--index-strategy",
        "unsafe-first-match",
        profile.torch_requirement,
        f"msvc-runtime=={MSVC_RUNTIME_VERSION}",
    ]
    if profile.triton_windows_version:
        command.append(f"triton-windows=={profile.triton_windows_version}")
    command.append(str(plan.wheel_path))
    return command


def _log_lines(log_path: Path, lines: Sequence[str]) -> None:
    """Append human-readable lines to the installer log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line.rstrip() + "\n")
        handle.flush()


def uv_environment(
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a deterministic uv environment with robust network settings."""
    environment = dict(os.environ if base is None else base)
    for key in list(environment):
        if key in _UV_BLOCKED_ENV:
            del environment[key]
    local_appdata = (
        environment.get("LOCALAPPDATA") or environment.get("HOME") or str(Path.home())
    )
    environment.update(
        {
            "UV_CACHE_DIR": str(Path(local_appdata) / "uv" / "cache"),
            "UV_HTTP_TIMEOUT": str(UV_HTTP_TIMEOUT_SECONDS),
            "UV_HTTP_CONNECT_TIMEOUT": str(UV_HTTP_CONNECT_TIMEOUT_SECONDS),
            "UV_HTTP_RETRIES": str(UV_HTTP_RETRIES),
            "UV_CONCURRENT_DOWNLOADS": str(UV_CONCURRENT_DOWNLOADS),
            # Redirected output otherwise repeats progress redraws in the log.
            "UV_NO_PROGRESS": "1",
        }
    )
    return environment


def activate_environment(
    final_env: Path,
    staging_env: Path,
    backup_env: Path,
) -> None:
    """Swap a successfully built staging environment into place.

    An existing working environment is moved aside and restored if the final
    rename fails. The backup is intentionally retained until the caller has
    verified the activated environment and committed its manifest.
    """
    if backup_env.exists():
        raise RuntimeError(
            f"previous runtime backup {backup_env} still exists; refusing to "
            "overwrite it. Ensure GALLOP is not running, then remove or rename "
            "the backup directory before retrying."
        )
    moved_old = False
    try:
        if final_env.exists():
            os.replace(final_env, backup_env)
            moved_old = True
        os.replace(staging_env, final_env)
    except OSError as exc:
        if moved_old and not final_env.exists() and backup_env.exists():
            try:
                os.replace(backup_env, final_env)
            except OSError:
                pass
        raise RuntimeError(
            f"could not replace runtime environment {final_env}; "
            f"is GALLOP still running? ({exc})"
        ) from exc


def copy_msvc_runtime_dlls(
    env_dir: Path,
    destination_dir: Path,
    log_path: Path | None = None,
) -> list[str]:
    """Copy app-local MSVC runtime DLLs into the bundled Python directory.

    The relocatable console-script launcher runs the base bundled python.exe, so
    Windows searches the bundled ``python`` directory for DLL dependencies, not
    the venv's ``Scripts`` directory. ``msvc-runtime`` installs its DLLs into
    ``env/Scripts`` (and the env root), so copy the runtime DLLs into the payload
    application directory to make them discoverable process-wide.
    """
    if not destination_dir.is_dir():
        raise FileNotFoundError(
            f"bundled Python directory does not exist: {destination_dir}"
        )
    sources = (env_dir / "Scripts", env_dir)
    # These two DLLs are already shipped beside python.exe and loaded by the
    # running installer helper Python process, so never overwrite them.
    keep_existing = {"vcruntime140.dll", "vcruntime140_1.dll"}
    copied: list[str] = []
    for name in MSVC_RUNTIME_DLLS:
        source = next(
            (base / name for base in sources if (base / name).is_file()),
            None,
        )
        if source is None:
            continue
        destination = destination_dir / name
        if destination.is_file():
            if name in keep_existing:
                continue
            try:
                if destination.stat().st_size == source.stat().st_size and filecmp.cmp(
                    source, destination, shallow=False
                ):
                    continue
            except OSError:
                pass
        try:
            shutil.copy2(source, destination)
        except OSError as exc:
            raise RuntimeError(
                f"could not install VC runtime DLL {name} into {destination_dir}: {exc}"
            ) from exc
        copied.append(name)
    if log_path is not None:
        if copied:
            _log_lines(
                log_path,
                [
                    f"copied VC runtime DLL into bundled Python directory: {name}"
                    for name in copied
                ],
            )
        else:
            _log_lines(
                log_path,
                ["VC runtime DLLs already present in bundled Python directory"],
            )
    return copied


def rollback_environment(final_env: Path, backup_env: Path) -> None:
    """Restore the previous environment without deleting a locked new one first.

    Renaming the failed environment aside works even while Defender or an indexer
    holds files inside it; deleting first can fail and strand the working backup.
    """
    failed_env = final_env.with_name(final_env.name + ".new")
    if final_env.exists():
        if failed_env.exists():
            shutil.rmtree(failed_env, ignore_errors=True)
        os.replace(final_env, failed_env)
    if backup_env.exists():
        os.replace(backup_env, final_env)
    if failed_env.exists():
        shutil.rmtree(failed_env, ignore_errors=True)


def _run_logged(
    command: Sequence[str],
    *,
    log_path: Path,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    on_line: Callable[[str], None] | None = None,
    timeout: float | None = None,
) -> None:
    """Run one external command, appending its output to the installer log.

    When ``on_line`` is supplied, stdout/stderr are streamed line-by-line and
    flushed to the log immediately so the installer can display live progress.
    ``timeout`` kills the child and raises after the given number of seconds.
    """
    _log_lines(log_path, ["$ " + " ".join(str(part) for part in command)])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    last_lines: list[str] = []
    with log_path.open("a", encoding="utf-8") as handle:
        if on_line is None:
            try:
                completed = subprocess.run(
                    list(command),
                    cwd=str(cwd) if cwd is not None else None,
                    env=dict(env) if env is not None else None,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"command timed out after {timeout:g} seconds: "
                    + " ".join(str(part) for part in command)
                ) from exc
            return_code = completed.returncode
        else:
            process = subprocess.Popen(
                list(command),
                cwd=str(cwd) if cwd is not None else None,
                env=dict(env) if env is not None else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            timed_out = False

            def _kill_timed_out() -> None:
                nonlocal timed_out
                timed_out = True
                try:
                    process.kill()
                except OSError:
                    pass

            timer = (
                threading.Timer(timeout, _kill_timed_out)
                if timeout is not None
                else None
            )
            if timer is not None:
                timer.start()
            try:
                try:
                    for line in process.stdout:
                        handle.write(line)
                        handle.flush()
                        clean = line.rstrip("\r\n")
                        if clean:
                            last_lines.append(clean)
                            if len(last_lines) > 5:
                                last_lines.pop(0)
                            on_line(clean)
                except BaseException:
                    try:
                        process.kill()
                    except OSError:
                        pass
                    process.wait()
                    raise
                return_code = process.wait()
            finally:
                if timer is not None:
                    timer.cancel()
                process.stdout.close()
            if timed_out:
                raise RuntimeError(
                    f"command timed out after {timeout:g} seconds: "
                    + " ".join(str(part) for part in command)
                )
    if return_code != 0:
        detail = ""
        if last_lines:
            detail = "\nlast output:\n" + "\n".join(last_lines[-3:])
        raise RuntimeError(
            f"command failed with exit code {return_code}: "
            + " ".join(str(part) for part in command)
            + detail
        )


def install_runtime(
    plan: InstallPlan,
    *,
    attempts: int = INSTALL_ATTEMPTS,
    retry_delay_seconds: float = INSTALL_RETRY_DELAY_SECONDS,
    reporter: ProgressReporter | None = None,
) -> None:
    """Create the managed environment and install the selected pinned stack."""
    for required in (plan.python_executable, plan.uv_executable, plan.wheel_path):
        if not required.is_file():
            raise FileNotFoundError(
                f"required installer payload is missing: {required}"
            )
    plan.log_path.parent.mkdir(parents=True, exist_ok=True)
    progress = reporter or ProgressReporter(progress_path_for(plan.log_path))
    progress.update(
        status="running",
        phase="starting",
        percent=0,
        message="Starting runtime installation",
        attempt=0,
        max_attempts=attempts,
        error="",
    )
    uv_env = uv_environment()
    lines = [
        "GALLOP managed runtime installation",
        f"app_dir={plan.app_dir}",
        f"env_dir={plan.env_dir}",
        f"profile={plan.profile.profile_id}",
        f"torch_version={plan.profile.torch_version}",
        f"torch_index_url={plan.profile.torch_index_url}",
        f"triton_windows_version={plan.profile.triton_windows_version or ''}",
        f"backend={plan.profile.backend}",
        f"wheel={plan.wheel_path.name}",
        "env_relocatable=True",
        f"source={plan.selection.source if plan.selection else 'manual'}",
        f"reason={plan.selection.reason if plan.selection else 'explicit profile'}",
        f"uv_http_timeout={uv_env['UV_HTTP_TIMEOUT']}",
        f"uv_http_retries={uv_env['UV_HTTP_RETRIES']}",
        f"uv_concurrent_downloads={uv_env['UV_CONCURRENT_DOWNLOADS']}",
        f"install_attempts={attempts}",
    ]
    _log_lines(plan.log_path, lines)
    staging_env = plan.env_dir.with_name(plan.env_dir.name + ".new")
    backup_env = plan.env_dir.with_name(plan.env_dir.name + ".old")
    progress.update(
        phase="venv",
        percent=3,
        message="Creating private Python environment",
    )
    try:
        _run_logged(
            [
                str(plan.uv_executable),
                "venv",
                "--no-config",
                "--relocatable",
                "--clear",
                "--python",
                str(plan.python_executable),
                str(staging_env),
            ],
            log_path=plan.log_path,
            cwd=plan.app_dir,
            env=uv_env,
        )
    except Exception:
        shutil.rmtree(staging_env, ignore_errors=True)
        raise
    env_python = environment_python(staging_env)
    install_command = build_uv_install_command(plan, env_python)
    install_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        _log_lines(
            plan.log_path,
            [f"dependency install attempt {attempt}/{attempts}"],
        )
        progress.update(
            status="running",
            phase="resolving",
            percent=max(progress.percent, 10),
            message=f"Resolving packages (attempt {attempt}/{attempts})",
            attempt=attempt,
            max_attempts=attempts,
            error="",
        )
        handler = UvProgressHandler(progress)
        try:
            _run_logged(
                install_command,
                log_path=plan.log_path,
                cwd=plan.app_dir,
                env=uv_env,
                on_line=handler.handle_line,
            )
            install_error = None
            break
        except Exception as exc:  # noqa: BLE001 - retry then re-raise below
            install_error = exc
            _log_lines(
                plan.log_path,
                [f"dependency install attempt {attempt} failed: {exc}"],
            )
            progress.update(
                phase="retrying",
                message=f"Attempt {attempt}/{attempts} failed",
                attempt=attempt,
                max_attempts=attempts,
                error=str(exc),
            )
            if attempt < attempts:
                delay = max(0.0, retry_delay_seconds) * attempt
                _log_lines(
                    plan.log_path,
                    [f"retrying after {delay:.0f} seconds"],
                )
                progress.update(
                    phase="retrying",
                    message=f"Retrying download in {delay:.0f}s (attempt {attempt + 1}/{attempts})",
                    attempt=attempt + 1,
                    max_attempts=attempts,
                    error=str(exc),
                )
                time.sleep(delay)
    if install_error is not None:
        shutil.rmtree(staging_env, ignore_errors=True)
        progress.update(
            status="error",
            phase="failed",
            message="Runtime installation failed",
            error=str(install_error),
        )
        raise install_error
    progress.update(
        phase="finalising",
        percent=max(progress.percent, 97),
        message="Writing runtime manifest",
        error="",
    )
    manifest = {
        **asdict(plan.profile),
        "profile_id": plan.profile.profile_id,
        "wheel": plan.wheel_path.name,
        "source": plan.selection.source if plan.selection else "manual",
        "reason": plan.selection.reason if plan.selection else "explicit profile",
        "uv_http_timeout": uv_env["UV_HTTP_TIMEOUT"],
        "uv_http_retries": uv_env["UV_HTTP_RETRIES"],
        "uv_concurrent_downloads": uv_env["UV_CONCURRENT_DOWNLOADS"],
    }
    manifest_temp = plan.app_dir / "runtime.json.tmp"
    manifest_temp.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    activated = False
    try:
        activate_environment(plan.env_dir, staging_env, backup_env)
        activated = True
        copied_runtime_dlls = copy_msvc_runtime_dlls(
            plan.env_dir,
            plan.python_executable.parent,
            plan.log_path,
        )
        _log_lines(
            plan.log_path,
            [f"vc_runtime_dlls_copied={len(copied_runtime_dlls)}"],
        )
        # Exercise the installed console-script trampoline from its final path.
        # uv's non-relocatable Windows launchers embed the staging path, so this
        # catches a broken launcher before the old environment is discarded.
        verify_command = [
            str(environment_script(plan.env_dir, "gallop-ui")),
            "--help",
        ]
        _run_logged(
            verify_command,
            log_path=plan.log_path,
            cwd=plan.app_dir,
            env=uv_env,
            timeout=VERIFY_TIMEOUT_SECONDS,
        )
        os.replace(manifest_temp, plan.app_dir / "runtime.json")
    except Exception as exc:
        rollback_error: OSError | None = None
        if activated:
            try:
                rollback_environment(plan.env_dir, backup_env)
            except OSError as rollback_exc:
                rollback_error = rollback_exc
        try:
            manifest_temp.unlink()
        except OSError:
            pass
        error_message = str(exc)
        if rollback_error is not None:
            error_message += (
                f" (rollback failed: {rollback_error}; previous environment "
                f"preserved at {backup_env})"
            )
        _log_lines(plan.log_path, [f"runtime verification failed: {error_message}"])
        progress.update(
            status="error",
            phase="failed",
            message="Runtime verification failed",
            error=error_message,
        )
        if rollback_error is not None:
            raise RuntimeError(error_message) from exc
        raise
    if backup_env.exists():
        shutil.rmtree(backup_env, ignore_errors=True)
    _log_lines(plan.log_path, ["installation completed successfully"])
    progress.update(
        status="success",
        phase="complete",
        percent=100,
        message="Installation complete",
        error="",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser used by the Inno Setup script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--app-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Installed GALLOP application directory.",
    )
    parser.add_argument(
        "--profile",
        default="auto",
        help="Profile id, 'auto', or 'cpu'.",
    )
    parser.add_argument(
        "--conservative-turing",
        action="store_true",
        help="Force the official Torch 2.6/Triton 3.2 stack for Turing GPUs.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Installer log path (defaults to <app-dir>/logs/install.log).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve and print the installation plan without installing.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the managed runtime provisioner and return a process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log_path = args.log or (args.app_dir / "logs" / "install.log")
    progress = ProgressReporter(progress_path_for(log_path))
    try:
        plan = build_install_plan(
            args.app_dir,
            profile_name=args.profile,
            conservative_turing=bool(args.conservative_turing),
            log_path=args.log,
        )
        if args.dry_run:
            sys.stdout.write(
                json.dumps(
                    {
                        "app_dir": str(plan.app_dir),
                        "env_dir": str(plan.env_dir),
                        "profile": plan.profile.profile_id,
                        "torch_version": plan.profile.torch_version,
                        "triton_windows_version": plan.profile.triton_windows_version,
                        "torch_index_url": plan.profile.torch_index_url,
                        "wheel": str(plan.wheel_path),
                        "log_path": str(plan.log_path),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
            return 0
        progress.update(
            status="running",
            phase="starting",
            percent=0,
            message="Starting runtime installation",
            attempt=0,
            max_attempts=INSTALL_ATTEMPTS,
            error="",
        )
        install_runtime(plan, reporter=progress)
        return 0
    except Exception as exc:
        progress.update(
            status="error",
            phase="failed",
            message=f"Runtime installation failed: {str(exc)[:180]}",
            error=str(exc),
        )
        logging.error("runtime installation failed: %s", exc)
        try:
            _log_lines(log_path, [traceback.format_exc()])
        except OSError:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

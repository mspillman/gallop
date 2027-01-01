"""Provision the private GALLOP Python environment from a Windows installer.

The installer unpacks a standalone Python runtime, ``uv.exe``, the installer
helper scripts and a GALLOP wheel into the app directory. This script runs with
that bundled Python, resolves the selected hardware profile, creates the
private environment and downloads/installs the exact pinned Torch, Triton and
GALLOP packages from the configured indexes.

It is deliberately standard-library-only and Windows-oriented; the profile
selection and command construction are unit-tested independently.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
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
    """Return the environment used for uv downloads with robust network settings."""
    environment = dict(os.environ if base is None else base)
    environment.update(
        {
            "UV_HTTP_TIMEOUT": str(UV_HTTP_TIMEOUT_SECONDS),
            "UV_HTTP_CONNECT_TIMEOUT": str(UV_HTTP_CONNECT_TIMEOUT_SECONDS),
            "UV_HTTP_RETRIES": str(UV_HTTP_RETRIES),
            "UV_CONCURRENT_DOWNLOADS": str(UV_CONCURRENT_DOWNLOADS),
            # Redirected output otherwise repeats progress redraws in the log.
            "UV_NO_PROGRESS": "1",
        }
    )
    return environment


def _run_logged(
    command: Sequence[str],
    *,
    log_path: Path,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> None:
    """Run one external command, appending its output to the installer log."""
    _log_lines(log_path, ["$ " + " ".join(str(part) for part in command)])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        completed = subprocess.run(
            list(command),
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed with exit code {completed.returncode}: "
            + " ".join(str(part) for part in command)
        )


def install_runtime(
    plan: InstallPlan,
    *,
    attempts: int = INSTALL_ATTEMPTS,
    retry_delay_seconds: float = INSTALL_RETRY_DELAY_SECONDS,
) -> None:
    """Create the managed environment and install the selected pinned stack."""
    for required in (plan.python_executable, plan.uv_executable, plan.wheel_path):
        if not required.is_file():
            raise FileNotFoundError(
                f"required installer payload is missing: {required}"
            )
    plan.log_path.parent.mkdir(parents=True, exist_ok=True)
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
        f"source={plan.selection.source if plan.selection else 'manual'}",
        f"reason={plan.selection.reason if plan.selection else 'explicit profile'}",
        f"uv_http_timeout={uv_env['UV_HTTP_TIMEOUT']}",
        f"uv_http_retries={uv_env['UV_HTTP_RETRIES']}",
        f"uv_concurrent_downloads={uv_env['UV_CONCURRENT_DOWNLOADS']}",
        f"install_attempts={attempts}",
    ]
    _log_lines(plan.log_path, lines)
    _run_logged(
        [
            str(plan.uv_executable),
            "venv",
            "--clear",
            "--python",
            str(plan.python_executable),
            str(plan.env_dir),
        ],
        log_path=plan.log_path,
        cwd=plan.app_dir,
        env=uv_env,
    )
    env_python = environment_python(plan.env_dir)
    install_command = build_uv_install_command(plan, env_python)
    install_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        _log_lines(
            plan.log_path,
            [f"dependency install attempt {attempt}/{attempts}"],
        )
        try:
            _run_logged(
                install_command,
                log_path=plan.log_path,
                cwd=plan.app_dir,
                env=uv_env,
            )
            install_error = None
            break
        except Exception as exc:  # noqa: BLE001 - retry then re-raise below
            install_error = exc
            _log_lines(
                plan.log_path,
                [f"dependency install attempt {attempt} failed: {exc}"],
            )
            if attempt < attempts:
                delay = max(0.0, retry_delay_seconds) * attempt
                _log_lines(
                    plan.log_path,
                    [f"retrying after {delay:.0f} seconds"],
                )
                time.sleep(delay)
    if install_error is not None:
        raise install_error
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
    (plan.app_dir / "runtime.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _log_lines(plan.log_path, ["installation completed successfully"])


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
        install_runtime(plan)
        return 0
    except Exception as exc:
        logging.error("runtime installation failed: %s", exc)
        try:
            log_path = args.log or (args.app_dir / "logs" / "install.log")
            _log_lines(log_path, [traceback.format_exc()])
        except OSError:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

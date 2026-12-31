"""Backend dispatch, compile-tier and cache-contract tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from gallop.core import chisqd_inputs, geometry, intensities
from gallop.core.backends import selector as backends
from gallop.core.backends import state as backend_state
from gallop.core.backends.cache import backend_cache, clear_process_caches
from gallop.core.backends.state import BackendDomain
from tests.core.backend_fixtures import (
    _always_cuda,
    _cpu_problem,
    _fake_triton_intensities,
    _geometry_inputs,
    _intensity_inputs,
)


def test_chain_dispatch_routes_auto_and_explicit_backends(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chain dispatch honours automatic selection, explicit overrides and compile refusal."""

    _structure, zm, _intt = _cpu_problem(data_dir)
    calls: list[str] = []
    fused_sentinel = torch.full((1,), 3.0)
    reference_sentinel = torch.full((1,), 4.0)

    def fake_fused(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record a fused call and return the fused sentinel."""
        del args, kwargs
        calls.append("fused")
        return fused_sentinel

    class FakeUnsupported(Exception):
        """Stand-in exception for the fake fused module."""

    def fake_reference(inputs: chisqd_inputs.ChisqdInputs) -> torch.Tensor:
        """Record a reference call and return the reference sentinel."""
        del inputs
        calls.append("reference")
        return reference_sentinel

    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    monkeypatch.setattr(backends, "triton_available", lambda: True)
    fake_module = SimpleNamespace(
        get_asymmetric_coords=fake_fused, Unsupported=FakeUnsupported
    )
    monkeypatch.setattr(
        "gallop.core.backends.zmchain_triton", fake_module, raising=False
    )
    monkeypatch.setattr(geometry, "_get_asymmetric_coords_reference", fake_reference)

    assert geometry.asymmetric_coords(_geometry_inputs(zm)) is fused_sentinel
    assert calls[-1] == "fused"
    assert (
        geometry.asymmetric_coords(_geometry_inputs(zm), backend="reference")
        is reference_sentinel
    )
    assert calls[-1] == "reference"
    assert (
        geometry.asymmetric_coords(_geometry_inputs(zm), backend="fused")
        is fused_sentinel
    )
    assert calls[-1] == "fused"
    assert (
        geometry.asymmetric_coords(_geometry_inputs(zm), backend="reference")
        is reference_sentinel
    )
    assert calls[-1] == "reference"
    with pytest.raises(backends.BackendUnavailableError, match="compile"):
        geometry.asymmetric_coords(_geometry_inputs(zm), backend="compile")


def test_intensity_dispatch_routes_auto_and_explicit_backends(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Intensity dispatch honours fused/reference overrides and never calls fused for reference."""

    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    calls: list[str] = []
    fused_sentinel = torch.full((1,), 5.0)
    reference_sentinel = torch.full((1,), 6.0)

    def fake_reference(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record a reference-tier call and return the reference sentinel."""
        del args, kwargs
        calls.append("reference")
        return reference_sentinel

    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    monkeypatch.setattr(
        "gallop.core.backends.intensities_triton",
        _fake_triton_intensities(calls, fused_sentinel),
        raising=False,
    )
    monkeypatch.setattr(
        intensities, "_intensities_from_symmetry_expansion", fake_reference
    )

    assert (
        intensities.calculate_intensities(_intensity_inputs(intt), coords)
        is fused_sentinel
    )
    assert calls[-1] == "fused"
    assert (
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="reference"
        )
        is reference_sentinel
    )
    assert calls[-1] == "reference"
    assert (
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="fused"
        )
        is fused_sentinel
    )
    assert calls[-1] == "fused"
    assert (
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="reference"
        )
        is reference_sentinel
    )
    assert calls[-1] == "reference"
    with pytest.raises(
        backends.BackendUnavailableError, match="compilation is disabled"
    ):
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="compile", allow_compile=False
        )


def test_auto_dispatch_falls_back_after_mid_run_fused_failure(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Automatic selection logs once and disables fused after a runtime kernel failure."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    reference_sentinel = torch.full((1,), 4.0)
    calls: list[str] = []

    class _FakeUnsupported(Exception):
        """Stand-in unsupported exception for the failing fused module."""

    def failing_fused(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Raise a runtime failure to exercise automatic fallback."""
        del args, kwargs
        calls.append("fused")
        raise RuntimeError("launch failure")

    def fake_reference(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Return a known reference-tier sentinel."""
        del args, kwargs
        calls.append("reference")
        return reference_sentinel

    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    monkeypatch.setattr(backends, "triton_available", lambda: True)
    backend_state.reset_fused_state(BackendDomain.GEOMETRY)
    backend_state.reset_fused_state(BackendDomain.INTENSITIES)
    monkeypatch.setattr(
        intensities, "_intensities_from_symmetry_expansion", fake_reference
    )
    monkeypatch.setattr(
        "gallop.core.backends.zmchain_triton",
        SimpleNamespace(
            get_asymmetric_coords=failing_fused, Unsupported=_FakeUnsupported
        ),
        raising=False,
    )
    monkeypatch.setattr(
        "gallop.core.backends.intensities_triton",
        _fake_triton_intensities(calls, reference_sentinel),
        raising=False,
    )
    monkeypatch.setattr(geometry, "_get_asymmetric_coords_reference", fake_reference)
    caplog.set_level("WARNING", logger="gallop.core.geometry")
    assert geometry.asymmetric_coords(_geometry_inputs(zm)) is reference_sentinel
    assert geometry.fused_disabled() is True
    assert calls.count("fused") == 1
    assert any("failed" in record.getMessage() for record in caplog.records)
    assert geometry.asymmetric_coords(_geometry_inputs(zm)) is reference_sentinel
    assert calls.count("fused") == 1
    # Explicit fused still surfaces the runtime error.
    backend_state.reset_fused_state(BackendDomain.GEOMETRY)
    with pytest.raises(RuntimeError, match="launch failure"):
        geometry.asymmetric_coords(_geometry_inputs(zm), backend="fused")

    class _RuntimeTritonModule:
        """Fake fused intensity module whose entry point raises at runtime."""

        class Unsupported(Exception):
            """Stand-in unsupported exception."""

        @staticmethod
        def calculate_intensities(*args: Any, **kwargs: Any) -> torch.Tensor:
            """Raise a runtime kernel failure."""
            del args, kwargs
            calls.append("intensity_fused")
            raise RuntimeError("intensity launch failure")

    monkeypatch.setattr(
        "gallop.core.backends.intensities_triton",
        _RuntimeTritonModule,
        raising=False,
    )
    caplog.clear()
    caplog.set_level("WARNING", logger="gallop.core.intensities")
    out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, allow_compile=False
    )
    assert out is reference_sentinel
    assert intensities.fused_disabled() is True
    assert calls.count("intensity_fused") == 1
    assert any("failed" in record.getMessage() for record in caplog.records)
    assert (
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, allow_compile=False
        )
        is reference_sentinel
    )
    assert calls.count("intensity_fused") == 1
    backend_state.reset_fused_state(BackendDomain.INTENSITIES)
    with pytest.raises(RuntimeError, match="intensity launch failure"):
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="fused"
        )


def test_intensity_dispatch_without_triton_skips_fused_and_compile(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CUDA auto intensity selection goes straight to eager reference without Triton."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    calls: list[str] = []
    reference_sentinel = torch.full((1,), 31.0)

    def fake_reference(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record and return an eager reference sentinel."""
        del args, kwargs
        calls.append("reference")
        return reference_sentinel

    def forbidden_compile(*args: Any, **kwargs: Any) -> Any:
        """Fail if the compile tier is attempted without Triton."""
        del args, kwargs
        calls.append("compile")
        raise AssertionError("compile tier must not be attempted without Triton")

    def forbidden_fused(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Fail if a fused module is attempted without Triton."""
        del args, kwargs
        calls.append("fused")
        raise AssertionError("fused tier must not be attempted without Triton")

    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    monkeypatch.setattr(backends, "triton_available", lambda: False)
    monkeypatch.setattr(intensities.torch, "compile", forbidden_compile)
    monkeypatch.setattr(
        intensities, "_intensities_from_symmetry_expansion", fake_reference
    )
    monkeypatch.setattr(
        "gallop.core.backends.intensities_triton",
        SimpleNamespace(
            calculate_intensities=forbidden_fused, Unsupported=RuntimeError
        ),
        raising=False,
    )

    out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, allow_compile=True
    )
    assert out is reference_sentinel
    assert calls == ["reference"]
    assert not backend_state.fused_disabled(BackendDomain.INTENSITIES)
    assert not backend_state.compilation_disabled()

    with pytest.raises(
        backends.BackendUnavailableError, match="Triton kernels are not available"
    ):
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="compile"
        )
    with pytest.raises(
        backends.BackendUnavailableError, match="Triton kernels are not available"
    ):
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="fused"
        )


def test_explicit_fused_errors_name_the_unmet_conditions(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit fused requests fail loudly with the capability reason instead of falling back."""
    _structure, zm, intt = _cpu_problem(data_dir)
    with pytest.raises(backends.BackendUnavailableError, match="not on CUDA"):
        geometry.asymmetric_coords(_geometry_inputs(zm), backend="fused")
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    with pytest.raises(backends.BackendUnavailableError, match="not on CUDA"):
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="fused"
        )
    with pytest.raises(backends.BackendUnavailableError, match="prefix"):
        intensities.calculate_intensities(
            _intensity_inputs({**intt, "intensity_calc_prefix_fs": None}),
            coords,
            backend="fused",
        )

    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    with pytest.raises(backends.BackendUnavailableError, match="float32"):
        geometry.asymmetric_coords(
            _geometry_inputs({**zm, "external": zm["external"].double()}),
            backend="fused",
        )
    widened = torch.cat(
        [zm["internal"], torch.zeros((zm["internal"].shape[0], 1))], dim=1
    )
    with pytest.raises(backends.BackendUnavailableError, match="torsion shadowing"):
        geometry.asymmetric_coords(
            _geometry_inputs({**zm, "internal": widened}), backend="fused"
        )


def test_compile_tier_trace_failure_disables_compile_and_falls_back(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failing first compile trace disables compilation for the process and uses the eager path."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    compile_calls: list[str] = []
    eager_calls: list[str] = []

    def failing_compiled(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Raise during trace to exercise the compile fallback path."""
        del args, kwargs
        compile_calls.append("call")
        raise RuntimeError("trace failure")

    def fake_compile(fn: Any, *, mode: str = "default", dynamic: bool = False) -> Any:
        """Return a fake compiled callable without invoking Inductor."""
        del fn, mode, dynamic
        compile_calls.append("compile")
        return failing_compiled

    def fake_reference(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record an eager reference call and return a sentinel."""
        del args, kwargs
        eager_calls.append("eager")
        return torch.full((1,), 9.0)

    monkeypatch.setattr(intensities.torch, "compile", fake_compile)
    backend_state.reset_compilation_state()
    monkeypatch.setattr(
        intensities, "_intensities_from_symmetry_expansion", fake_reference
    )
    caplog.set_level("WARNING", logger="gallop.core.intensities")

    first = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    assert torch.equal(first, torch.full((1,), 9.0))
    assert intensities.compilation_disabled() is True
    trace_state = backend_state.compiled_intensities_state()
    assert trace_state.callable is None
    assert trace_state.mode is None
    assert compile_calls == ["compile", "call"]
    assert eager_calls == ["eager"]
    second = intensities.calculate_intensities(_intensity_inputs(intt), coords)
    assert torch.equal(second, torch.full((1,), 9.0))
    assert compile_calls == ["compile", "call"]
    assert eager_calls == ["eager", "eager"]
    assert any("failed to trace" in record.getMessage() for record in caplog.records)


def test_compile_tier_construction_failure_disables_compile_and_falls_back(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A torch.compile construction failure disables compilation and uses the eager reference."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    compile_calls: list[str] = []
    eager_calls: list[str] = []
    eager_sentinel = torch.full((1,), 21.0)

    def failing_compile(
        fn: Any, *, mode: str = "default", dynamic: bool = False
    ) -> Any:
        """Raise while constructing the compiled callable."""
        del fn, mode, dynamic
        compile_calls.append("compile")
        raise RuntimeError("construction failure")

    def fake_reference(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record an eager reference call and return a sentinel."""
        del args, kwargs
        eager_calls.append("eager")
        return eager_sentinel

    monkeypatch.setattr(intensities.torch, "compile", failing_compile)
    monkeypatch.setattr(
        intensities, "_intensities_from_symmetry_expansion", fake_reference
    )
    backend_state.reset_compilation_state()
    caplog.set_level("WARNING", logger="gallop.core.intensities")

    first = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    assert torch.equal(first, eager_sentinel)
    assert intensities.compilation_disabled() is True
    assert compile_calls == ["compile"]
    assert eager_calls == ["eager"]
    second = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="auto"
    )
    assert torch.equal(second, eager_sentinel)
    assert compile_calls == ["compile"]
    assert eager_calls == ["eager", "eager"]
    assert any(
        "failed to construct" in record.getMessage() for record in caplog.records
    )


def test_compile_tier_compiles_generic_expansion_for_every_space_group(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compile tier compiles the branch-free generic expansion with the requested mode."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    compile_calls: list[tuple[str, str, bool]] = []
    default_sentinel = torch.full((1,), 7.0)
    overhead_sentinel = torch.full((1,), 17.0)

    def fake_compile(fn: Any, *, mode: str = "default", dynamic: bool = False) -> Any:
        """Record the compiled function and return a mode-specific sentinel."""
        compile_calls.append((fn.__name__, mode, dynamic))
        sentinel = default_sentinel if mode == "default" else overhead_sentinel
        return lambda *args, **kwargs: sentinel

    monkeypatch.setattr(intensities.torch, "compile", fake_compile)
    backend_state.reset_compilation_state()
    out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    assert torch.equal(out, default_sentinel)
    assert compile_calls == [("_intensities_from_symmetry_expansion", "default", False)]

    out = intensities.calculate_intensities(
        _intensity_inputs(intt),
        coords,
        backend="compile",
        compile_mode="reduce-overhead",
    )
    assert torch.equal(out, overhead_sentinel)
    assert compile_calls == [
        ("_intensities_from_symmetry_expansion", "default", False),
        ("_intensities_from_symmetry_expansion", "reduce-overhead", False),
    ]
    with pytest.raises(ValueError, match="unsupported compile_mode"):
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, compile_mode="fast"
        )


def test_compile_tier_warm_call_failure_disables_compile_and_falls_back(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A compiled failure after warm-up disables compilation and falls back to eager."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    compiled_calls: list[str] = []
    eager_calls: list[str] = []
    compiled_sentinel = torch.full((1,), 13.0)
    eager_sentinel = torch.full((1,), 14.0)

    def flaky_compiled(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Succeed on the first call and raise on later warm calls."""
        del args, kwargs
        compiled_calls.append("call")
        if len(compiled_calls) == 1:
            return compiled_sentinel
        raise RuntimeError("runtime failure")

    def fake_compile(fn: Any, *, mode: str = "default", dynamic: bool = False) -> Any:
        """Return the flaky compiled callable without invoking Inductor."""
        del fn, mode, dynamic
        return flaky_compiled

    def fake_reference(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record an eager reference call and return a sentinel."""
        del args, kwargs
        eager_calls.append("eager")
        return eager_sentinel

    monkeypatch.setattr(intensities.torch, "compile", fake_compile)
    monkeypatch.setattr(
        intensities, "_intensities_from_symmetry_expansion", fake_reference
    )
    backend_state.reset_compilation_state()
    caplog.set_level("WARNING", logger="gallop.core.intensities")

    first = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    assert torch.equal(first, compiled_sentinel)
    assert backend_state.compiled_intensities_state().warmed is True
    second = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    assert torch.equal(second, eager_sentinel)
    assert intensities.compilation_disabled() is True
    assert compiled_calls == ["call", "call"]
    assert eager_calls == ["eager"]
    assert any("failed to run" in record.getMessage() for record in caplog.records)


def test_cpu_auto_selection_skips_compile_and_uses_reference(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatic CPU selection resolves to the reference tier without calling torch.compile."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    compile_calls: list[str] = []
    reference_calls: list[str] = []
    reference_sentinel = torch.full((1,), 11.0)

    def unexpected_compile(
        fn: Any, *, mode: str = "default", dynamic: bool = False
    ) -> Any:
        """Record and fail if automatic CPU selection attempts to compile."""
        del fn, mode, dynamic
        compile_calls.append("compile")
        raise AssertionError("CPU automatic selection must not compile")

    def fake_reference(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record a reference-tier call and return a sentinel."""
        del args, kwargs
        reference_calls.append("reference")
        return reference_sentinel

    monkeypatch.setattr(intensities.torch, "compile", unexpected_compile)
    monkeypatch.setattr(
        intensities, "_intensities_from_symmetry_expansion", fake_reference
    )
    backend_state.reset_compilation_state()
    backend_state.reset_fused_state(BackendDomain.INTENSITIES)

    out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="auto", allow_compile=True
    )
    assert torch.equal(out, reference_sentinel)
    default_out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, allow_compile=True
    )
    assert torch.equal(default_out, reference_sentinel)
    assert compile_calls == []
    assert reference_calls == ["reference", "reference"]


def test_cuda_auto_selection_compiles_generic_expansion_when_fused_unavailable(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatic CUDA selection falls through to the compiled generic expansion."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    compile_calls: list[tuple[str, str, bool]] = []
    compiled_sentinel = torch.full((1,), 12.0)

    def fake_compile(fn: Any, *, mode: str = "default", dynamic: bool = False) -> Any:
        """Record the compiled generic expansion without running Inductor."""
        compile_calls.append((fn.__name__, mode, dynamic))
        return lambda *args, **kwargs: compiled_sentinel

    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    backend_state.mark_fused_disabled(BackendDomain.INTENSITIES)
    monkeypatch.setattr(intensities.torch, "compile", fake_compile)
    backend_state.reset_compilation_state()

    out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="auto", allow_compile=True
    )
    assert torch.equal(out, compiled_sentinel)
    assert compile_calls == [("_intensities_from_symmetry_expansion", "default", False)]


def test_compile_selection_logs_once_without_stdout(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Successful compile-tier selection logs one INFO record per process and emits no stdout."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()

    def fake_compiled(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Return a compiled-tier sentinel."""
        del args, kwargs
        return torch.full((1,), 8.0)

    def fake_compile(fn: Any, *, mode: str = "default", dynamic: bool = False) -> Any:
        """Return the fake compiled callable without running Inductor."""
        del fn, mode, dynamic
        return fake_compiled

    monkeypatch.setattr(intensities.torch, "compile", fake_compile)
    backend_state.reset_compilation_state()
    caplog.set_level("INFO", logger="gallop.core.intensities")

    first = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    second = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    assert torch.equal(first, torch.full((1,), 8.0))
    assert torch.equal(second, torch.full((1,), 8.0))
    messages = [
        record.getMessage()
        for record in caplog.records
        if "using torch.compile" in record.getMessage()
    ]
    assert len(messages) == 1
    assert capsys.readouterr().out == ""


def test_reference_dispatch_emits_no_stdout(
    data_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reference-tier coordinate and intensity dispatch do not write announcements to stdout."""
    _structure, zm, intt = _cpu_problem(data_dir)
    capsys.readouterr()
    coords = geometry.asymmetric_coords(_geometry_inputs(zm), backend="reference")
    out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="reference"
    )
    assert out.shape[0] == coords.shape[0]
    assert capsys.readouterr().out == ""


def test_coordinate_layout_conversion_is_exact_and_shapes_survive_n1(
    data_dir: Path,
) -> None:
    """Sample-major and atom-major conversion is an exact permutation, including at one sample."""
    _structure, zm, intt = _cpu_problem(data_dir, n_samples=5)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    atom_major = coords.permute(1, 2, 0).contiguous()
    assert atom_major.shape == (coords.shape[1], 3, coords.shape[0])
    assert torch.equal(atom_major.permute(2, 0, 1).contiguous(), coords)

    sample_out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="reference"
    )
    atom_out = intensities.calculate_intensities(
        _intensity_inputs(intt),
        atom_major,
        backend="reference",
        coords_sample_major=False,
    )
    assert torch.equal(sample_out, atom_out)

    coords_one = coords[:1]
    atom_one = coords_one.permute(1, 2, 0).contiguous()
    out_one = intensities.calculate_intensities(
        _intensity_inputs(intt),
        atom_one,
        backend="reference",
        coords_sample_major=False,
    )
    assert coords_one.shape == (1, coords.shape[1], 3)
    assert atom_one.shape == (coords.shape[1], 3, 1)
    assert out_one.shape == (1, sample_out.shape[1])


def test_noncontiguous_hkl_matches_contiguous_reference_output(
    data_dir: Path,
) -> None:
    """Transposed-stride hkl through the reference tier gives identical intensities."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    hkl = intt["hkl"]
    hkl_noncontig = hkl.t().contiguous().t()
    assert not hkl_noncontig.is_contiguous()
    contiguous_out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="reference"
    )
    noncontig_out = intensities.calculate_intensities(
        _intensity_inputs({**intt, "hkl": hkl_noncontig}), coords, backend="reference"
    )
    assert torch.equal(contiguous_out, noncontig_out)


def test_coset_halving_handles_fractional_translations_modulo_lattice() -> None:
    """Centric halving recognises inversion cosets when translations differ by lattice vectors."""
    pytest.importorskip("triton")
    from gallop.core.backends import intensities_triton as ti
    from gallop.core.space_group import resolve_space_group

    for it_number, setting in ((14, "b1"), (48, "1")):
        space_group = resolve_space_group(it_number=it_number, setting=setting)
        affine = torch.tensor(space_group.affine_matrices, dtype=torch.float64)
        _tinv, reps = ti._coset_halving(affine)
        assert len(reps) == len(space_group.symmetry_ops) // 2


def test_static_intensity_cache_reuses_coset_analysis_and_keys_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated static-tensor lookups recompute coset analysis once and dtype is part of the key."""
    pytest.importorskip("triton")
    from gallop.core.backends import intensities_triton as ti

    affine = torch.eye(4, dtype=torch.float32).unsqueeze(0)
    hkl = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float32)
    prefix = torch.ones((2, 2), dtype=torch.float32)
    original = ti._coset_halving
    calls: list[str] = []

    def counted(affine_in: torch.Tensor) -> tuple[Any, ...]:
        """Count coset-halving calls and delegate to the original implementation."""
        calls.append("coset")
        return original(affine_in)

    clear_process_caches()
    monkeypatch.setattr(ti, "_coset_halving", counted)
    first = ti._static_tensors(affine, hkl, prefix, True)
    for _ in range(199):
        again = ti._static_tensors(affine, hkl, prefix, True)
        assert again is first
    assert len(calls) == 1
    cache_key = ti._static_cache_key(affine, hkl, prefix, True)
    keepalive = backend_cache("static")[cache_key][-1]
    assert keepalive[0] is affine
    assert keepalive[1] is hkl
    assert keepalive[2] is prefix

    key32 = ti._static_cache_key(affine, hkl, prefix, True)
    key64 = ti._static_cache_key(affine.double(), hkl, prefix.double(), True)
    assert str(torch.float32) in key32
    assert str(torch.float64) in key64
    assert key32 != key64
    assert str(affine.device) in key32
    assert str(affine.double().device) in key64
    hkl_strided = torch.as_strided(hkl, hkl.shape, (1, 3))
    assert ti._static_cache_key(affine, hkl_strided, prefix, True) != key32


def test_cart_cache_key_includes_strides() -> None:
    """The shared-cartesian cache key distinguishes equal-shape views with different strides."""
    pytest.importorskip("triton")
    from gallop.core.backends import zmchain_triton as zt

    storage = torch.zeros((32,), dtype=torch.float32)
    contiguous = torch.as_strided(storage, (2, 3, 3), (9, 3, 1))
    strided = torch.as_strided(storage, (2, 3, 3), (1, 3, 9))
    assert contiguous.data_ptr() == strided.data_ptr()
    assert zt._cart_cache_key(contiguous) != zt._cart_cache_key(strided)
    assert zt._cart_cache_key(contiguous)[2] == contiguous.stride()


def test_fragment_cache_key_includes_shape_dtype_and_device() -> None:
    """The fragment topology key combines object identity with shape, dtype and device."""
    pytest.importorskip("triton")
    from gallop.core.backends import zmchain_triton as zt

    base = torch.zeros((4, 3), dtype=torch.float32)
    changed_shape = torch.zeros((5, 3), dtype=torch.float32)
    changed_dtype = torch.zeros((4, 3), dtype=torch.float64)
    changed_device = torch.empty((4, 3), dtype=torch.float32, device="meta")
    base_key = zt._tensor_cache_key(base)
    assert base_key == (id(base), (4, 3), str(torch.float32), str(base.device))
    assert zt._tensor_cache_key(changed_shape)[1] == (5, 3)
    assert zt._tensor_cache_key(changed_dtype)[2] == str(torch.float64)
    assert zt._tensor_cache_key(changed_device)[3] == str(changed_device.device)
    assert (
        len(
            {
                base_key,
                zt._tensor_cache_key(changed_shape),
                zt._tensor_cache_key(changed_dtype),
                zt._tensor_cache_key(changed_device),
            }
        )
        == 4
    )
    assert zt._fragment_cache_key((base, changed_shape)) == (
        base_key,
        zt._tensor_cache_key(changed_shape),
    )


def test_backend_selection_has_no_ambient_environment_access() -> None:
    """Backend dispatch and kernel modules receive configuration explicitly."""
    backends_dir = Path(backends.__file__).parent
    core_dir = backends_dir.parent
    for path in (
        core_dir / "geometry.py",
        core_dir / "intensities.py",
        backends_dir / "zmchain_triton.py",
        backends_dir / "zmchain_triton_kernels.py",
        backends_dir / "intensities_triton.py",
        backends_dir / "intensities_triton_kernels.py",
        backends_dir / "restraints_triton.py",
        backends_dir / "restraints_triton_kernels.py",
    ):
        assert "os.environ" not in path.read_text()
    from gallop.core.backends import zmchain_triton

    assert zmchain_triton.DEFAULT_BLOCK_S == 128


def test_fused_tier_import_failure_falls_back_or_raises_for_explicit(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failed fused module import disables auto fallback and errors for explicit requests."""
    from gallop.core.backends import state as state_module

    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    monkeypatch.setattr(backends, "triton_available", lambda: True)
    backend_state.reset_fused_state(BackendDomain.GEOMETRY)
    backend_state.reset_fused_state(BackendDomain.INTENSITIES)

    def missing_import(name: str) -> Any:
        """Simulate a missing fused backend module."""
        raise ImportError(f"missing {name}")

    monkeypatch.setattr(backend_state, "load_backend_module", missing_import)
    monkeypatch.setattr(
        geometry, "_get_asymmetric_coords_reference", lambda inputs: coords
    )
    reference_sentinel = torch.full((1,), 3.0)
    monkeypatch.setattr(
        intensities,
        "_intensities_from_symmetry_expansion",
        lambda *args: reference_sentinel,
    )
    caplog.set_level("WARNING", logger="gallop.core.geometry")
    out = geometry.asymmetric_coords(_geometry_inputs(zm))
    assert out is coords
    assert geometry.fused_disabled() is True
    assert any("unavailable" in record.getMessage() for record in caplog.records)
    with pytest.raises(backends.BackendUnavailableError, match="missing"):
        geometry.asymmetric_coords(_geometry_inputs(zm), backend="fused")
    caplog.set_level("WARNING", logger="gallop.core.intensities")
    result = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="auto", allow_compile=False
    )
    assert result is reference_sentinel
    assert intensities.fused_disabled() is True
    with pytest.raises(backends.BackendUnavailableError, match="missing"):
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="fused"
        )
    assert state_module is backend_state

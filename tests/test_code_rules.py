"""Repository audit for the standing documentation and type-annotation rules."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTIVE_ROOTS = (ROOT / "src" / "gallop", ROOT / "tests")

ALLOWED_ENVIRONMENT_ACCESS: dict[str, set[str]] = {}


def _python_files() -> list[Path]:
    """Return active project Python files, excluding the historical repro archive."""
    files: list[Path] = []
    for base in ACTIVE_ROOTS:
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts or "tests/tools/repro" in path.as_posix():
                continue
            files.append(path)
    return files


def _missing_rules(path: Path) -> list[str]:
    """List functions in one module missing a docstring or a complete type signature."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if ast.get_docstring(node) is None:
            problems.append(
                f"{path.relative_to(ROOT)}:{node.lineno} {node.name}: missing docstring"
            )
        annotations = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        if node.args.vararg is not None:
            annotations.append(node.args.vararg)
        if node.args.kwarg is not None:
            annotations.append(node.args.kwarg)
        missing_args = [
            arg.arg
            for arg in annotations
            if arg.arg not in ("self", "cls") and arg.annotation is None
        ]
        if missing_args or node.returns is None:
            problems.append(
                f"{path.relative_to(ROOT)}:{node.lineno} {node.name}: "
                f"missing annotations ({', '.join(missing_args) or 'return'})"
            )
        defaults = [None] * (len(node.args.args) - len(node.args.defaults)) + list(
            node.args.defaults
        )
        for arg, default in zip(node.args.args, defaults):
            if (
                isinstance(default, ast.Constant)
                and default.value is None
                and arg.annotation is not None
            ):
                annotation = ast.unparse(arg.annotation)
                if not any(
                    token in annotation for token in ("None", "Any", "Optional")
                ):
                    problems.append(
                        f"{path.relative_to(ROOT)}:{node.lineno} {node.name}: "
                        f"parameter {arg.arg} defaults to None but annotation is {annotation}"
                    )
    return problems


def test_active_functions_have_docstrings_and_type_annotations() -> None:
    """Every active function must have a docstring and full parameter/return annotations."""
    problems: list[str] = []
    for path in _python_files():
        problems.extend(_missing_rules(path))
    assert not problems, "Code-rule violations:\n" + "\n".join(problems)


def _triton_jit_annotation_problems(path: Path) -> list[str]:
    """List @triton.jit functions whose annotations are not valid in kernel scope."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        is_jit = any(
            "triton.jit" in ast.unparse(decorator) for decorator in node.decorator_list
        )
        if not is_jit:
            continue
        arguments = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        if node.args.vararg is not None:
            arguments.append(node.args.vararg)
        if node.args.kwarg is not None:
            arguments.append(node.args.kwarg)
        annotations: list[ast.expr | None] = [arg.annotation for arg in arguments]
        annotations.append(node.returns)
        for annotation in annotations:
            if annotation is None:
                continue
            if isinstance(annotation, ast.Constant) and isinstance(
                annotation.value, str
            ):
                continue
            text = ast.unparse(annotation)
            if text == "None" or text == "tl.tensor" or text == "tl.constexpr":
                continue
            problems.append(
                f"{path.relative_to(ROOT)}:{node.lineno} {node.name}: "
                f"invalid Triton kernel annotation {text!r}"
            )
    return problems


def test_triton_jit_functions_use_triton_scope_annotations() -> None:
    """Triton JIT annotations must use tl.* or quoted types, never typing names."""
    problems: list[str] = []
    for path in _python_files():
        problems.extend(_triton_jit_annotation_problems(path))
    assert not problems, "Triton annotation violations:\n" + "\n".join(problems)


def _is_environ_node(node: ast.AST) -> bool:
    """Return whether a syntax node accesses os.environ."""
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id in {"os", "_os"}
    )


def _environment_accesses(path: Path) -> set[str]:
    """Return literal environment variable names read or written in one module."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and _is_environ_node(func.value)
            ):
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    names.add(node.args[0].value)
            elif (
                isinstance(func, ast.Attribute)
                and func.attr == "getenv"
                and isinstance(func.value, ast.Name)
                and func.value.id in {"os", "_os"}
            ):
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    names.add(node.args[0].value)
        elif isinstance(node, ast.Subscript) and _is_environ_node(node.value):
            if isinstance(node.slice, ast.Constant) and isinstance(
                node.slice.value, str
            ):
                names.add(node.slice.value)
    return names


def test_environment_access_is_absent_from_package_modules() -> None:
    """Configuration reads environment variables only through pydantic-settings."""
    problems: list[str] = []
    for path in sorted((ROOT / "src" / "gallop").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(ROOT).as_posix()
        allowed = ALLOWED_ENVIRONMENT_ACCESS.get(relative, set())
        unexpected = _environment_accesses(path) - allowed
        if unexpected:
            problems.append(f"{relative}: {sorted(unexpected)}")
    assert not problems, "Unapproved environment access:\n" + "\n".join(problems)


SEMANTIC_SIGNATURES: dict[str, set[str]] = {
    "src/gallop/core/geometry.py": {"asymmetric_coords"},
    "src/gallop/core/intensities.py": {"calculate_intensities"},
    "src/gallop/core/chisqd.py": {"calc_int_chisqd", "get_chisqd"},
}


def test_semantic_signatures_have_no_variadic_arguments() -> None:
    """The four numerical entry points expose explicit typed keyword signatures."""
    problems: list[str] = []
    for relative, names in SEMANTIC_SIGNATURES.items():
        tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
        found = {
            node.name: node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in names
        }
        for name in sorted(names):
            node = found.get(name)
            if node is None:
                problems.append(f"{relative}: missing {name}")
                continue
            if node.args.vararg is not None or node.args.kwarg is not None:
                problems.append(f"{relative}:{node.lineno} {name} uses *args/**kwargs")
    assert not problems, "Semantic signature violations:\n" + "\n".join(problems)


def _print_call_lines(path: Path) -> list[int]:
    """Return line numbers of direct print() calls in one module."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    lines: list[int] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
        ):
            lines.append(node.lineno)
    return lines


def test_package_modules_do_not_call_print() -> None:
    """Package modules use logging rather than print; only command-line tools may print."""
    problems: list[str] = []
    for path in sorted((ROOT / "src" / "gallop").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(ROOT).as_posix()
        lines = _print_call_lines(path)
        if lines:
            problems.append(f"{relative}:{lines}")
    assert not problems, "print() calls in package modules:\n" + "\n".join(problems)


def test_package_modules_do_not_use_torch_jit() -> None:
    """Package modules use eager PyTorch or Triton kernels, never TorchScript."""
    problems: list[str] = []
    for path in sorted((ROOT / "src" / "gallop").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        if "torch.jit" in text:
            problems.append(path.relative_to(ROOT).as_posix())
    assert not problems, "TorchScript references in package modules:\n" + "\n".join(
        problems
    )

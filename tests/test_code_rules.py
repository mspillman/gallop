"""Repository audit for the standing documentation and type-annotation rules."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTIVE_ROOTS = (ROOT / "gallop", ROOT / "tests")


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
            problems.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.name}: missing docstring")
        annotations = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        if node.args.vararg is not None:
            annotations.append(node.args.vararg)
        if node.args.kwarg is not None:
            annotations.append(node.args.kwarg)
        missing_args = [
            arg.arg for arg in annotations
            if arg.arg not in ("self", "cls") and arg.annotation is None
        ]
        if missing_args or node.returns is None:
            problems.append(
                f"{path.relative_to(ROOT)}:{node.lineno} {node.name}: "
                f"missing annotations ({', '.join(missing_args) or 'return'})"
            )
        defaults = [None] * (len(node.args.args) - len(node.args.defaults)) + list(node.args.defaults)
        for arg, default in zip(node.args.args, defaults):
            if isinstance(default, ast.Constant) and default.value is None and arg.annotation is not None:
                annotation = ast.unparse(arg.annotation)
                if not any(token in annotation for token in ("None", "Any", "Optional")):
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
            "triton.jit" in ast.unparse(decorator)
            for decorator in node.decorator_list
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
            if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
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

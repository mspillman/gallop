"""Repository audit for the standing documentation and type-annotation rules."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTIVE_ROOTS = (ROOT / "src" / "gallop", ROOT / "tests")

_DYNAMIC_ENVIRONMENT_ACCESS = "<dynamic>"

ALLOWED_ENVIRONMENT_ACCESS: dict[str, set[str]] = {
    # Workspace-root resolution reads these documented platform/override names.
    "src/gallop/ui/workspace.py": {
        "GALLOP_UI_WORKSPACE_ROOT",
        "USERPROFILE",
        "XDG_DOCUMENTS_DIR",
    },
    # Diagnostics only enumerates GALLOP_* overrides for display; it never
    # configures application behaviour from them.
    "src/gallop/ui/capabilities.py": {_DYNAMIC_ENVIRONMENT_ACCESS},
}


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


_ENVIRON_METHODS = {"get", "pop", "setdefault"}


def _imported_environment_aliases(
    tree: ast.Module,
) -> tuple[set[str], set[str], set[str]]:
    """Return aliases bound to os, os.environ and os.getenv in one module."""
    os_modules: set[str] = set()
    # Bare names are tracked too so direct ``environ.get``/``environ[...]`` or
    # ``getenv(...)`` usage is caught even if the import binding is indirect.
    environ_aliases: set[str] = {"environ"}
    getenv_aliases: set[str] = {"getenv"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    os_modules.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            for alias in node.names:
                bound_name = alias.asname or alias.name
                if alias.name == "environ":
                    environ_aliases.add(bound_name)
                elif alias.name == "getenv":
                    getenv_aliases.add(bound_name)
    return os_modules, environ_aliases, getenv_aliases


def _is_os_module_alias(node: ast.AST, os_modules: set[str]) -> bool:
    """Return whether a syntax node references a bound os module alias."""
    return isinstance(node, ast.Name) and node.id in os_modules


def _is_environ_node(
    node: ast.AST, *, os_modules: set[str], environ_aliases: set[str]
) -> bool:
    """Return whether a syntax node accesses os.environ or an imported environ alias."""
    if isinstance(node, ast.Name) and node.id in environ_aliases:
        return True
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and _is_os_module_alias(node.value, os_modules)
    )


def _call_environment_name(node: ast.Call) -> str:
    """Return the literal environment variable name from a call or a dynamic marker."""
    if (
        node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        return node.args[0].value
    return _DYNAMIC_ENVIRONMENT_ACCESS


def _environment_accesses_in_source(source: str) -> set[str]:
    """Return environment variable names read or written in one Python module source."""
    tree = ast.parse(source)
    os_modules, environ_aliases, getenv_aliases = _imported_environment_aliases(tree)
    names: set[str] = set()
    consumed_environ_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr in _ENVIRON_METHODS
                and _is_environ_node(
                    func.value,
                    os_modules=os_modules,
                    environ_aliases=environ_aliases,
                )
            ):
                consumed_environ_nodes.add(id(func.value))
                names.add(_call_environment_name(node))
            elif (
                isinstance(func, ast.Attribute)
                and func.attr == "getenv"
                and _is_os_module_alias(func.value, os_modules)
            ):
                names.add(_call_environment_name(node))
            elif isinstance(func, ast.Name) and func.id in getenv_aliases:
                names.add(_call_environment_name(node))
        elif isinstance(node, ast.Subscript) and _is_environ_node(
            node.value, os_modules=os_modules, environ_aliases=environ_aliases
        ):
            consumed_environ_nodes.add(id(node.value))
            if isinstance(node.slice, ast.Constant) and isinstance(
                node.slice.value, str
            ):
                names.add(node.slice.value)
            else:
                names.add(_DYNAMIC_ENVIRONMENT_ACCESS)
    # Any remaining bare os.environ/environ reference (for example passed as a
    # mapping or enumerated) is dynamic environment access and must be allowed
    # explicitly for that module.
    for node in ast.walk(tree):
        if id(node) in consumed_environ_nodes:
            continue
        if isinstance(node, ast.Attribute) and _is_environ_node(
            node, os_modules=os_modules, environ_aliases=environ_aliases
        ):
            names.add(_DYNAMIC_ENVIRONMENT_ACCESS)
        elif isinstance(node, ast.Name) and _is_environ_node(
            node, os_modules=os_modules, environ_aliases=environ_aliases
        ):
            names.add(_DYNAMIC_ENVIRONMENT_ACCESS)
    return names


def _environment_accesses(path: Path) -> set[str]:
    """Return environment variable names read or written in one module."""
    return _environment_accesses_in_source(path.read_text(encoding="utf-8"))


def test_environment_access_detection_covers_import_aliases() -> None:
    """The environment gate detects direct and aliased os.environ/os.getenv access."""
    cases: list[tuple[str, set[str]]] = [
        ('import os\nos.environ.get("ALPHA")\n', {"ALPHA"}),
        ('import os as _os\n_os.environ["BETA"]\n', {"BETA"}),
        ('import os\nos.getenv("GAMMA")\n', {"GAMMA"}),
        ('from os import environ\nenviron.get("DELTA")\n', {"DELTA"}),
        ('from os import environ as env\nenv["EPSILON"]\n', {"EPSILON"}),
        ('from os import getenv\ngetenv("ZETA")\n', {"ZETA"}),
        ('from os import getenv as read_env\nread_env("ETA")\n', {"ETA"}),
        ("from os import environ\nenviron.get(name)\n", {"<dynamic>"}),
        ('from os import environ\nenviron.pop("THETA", None)\n', {"THETA"}),
        ('environ["IOTA"]\n', {"IOTA"}),
        ('getenv("KAPPA")\n', {"KAPPA"}),
        ("from os import environ\n", set()),
        ("import os\nos.environ.items()\n", {"<dynamic>"}),
        ("import os\nmapping = os.environ\n", {"<dynamic>"}),
        ("from os import environ\nenviron.copy()\n", {"<dynamic>"}),
    ]
    for source, expected in cases:
        assert _environment_accesses_in_source(source) == expected


def test_environment_access_is_absent_from_package_modules() -> None:
    """Environment reads are either pydantic-settings or explicitly allowlisted UI reads."""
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
    """The four numerical entry points expose explicit annotations without variadic arguments."""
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


def test_package_initialisers_do_not_export_private_names() -> None:
    """Package initialisers must only expose public interface names, never private re-exports."""
    problems: list[str] = []
    for path in sorted((ROOT / "src" / "gallop").rglob("__init__.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            for alias in node.names:
                bound = alias.asname or alias.name
                if bound.startswith("_"):
                    problems.append(
                        f"{path.relative_to(ROOT)}:{node.lineno}: private re-export {bound}"
                    )
    assert not problems, "Private __init__ re-exports:\n" + "\n".join(problems)


_PLAN_JARGON = re.compile(
    r"\b(?:Phase\s+\d+|refactor gate|workstream)\b", re.IGNORECASE
)


def test_active_files_contain_no_plan_ids_or_workstream_jargon() -> None:
    """Active code, tests and docs must be self-contained without internal plan labels."""
    problems: list[str] = []
    for path in _python_files():
        if path.name == "test_code_rules.py":
            continue
        text = path.read_text(encoding="utf-8")
        for match in _PLAN_JARGON.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            problems.append(
                f"{path.relative_to(ROOT)}:{line}: forbidden plan/workstream wording {match.group(0)!r}"
            )
    for doc in (ROOT / "README.md", ROOT / "tests" / "tools" / "README.md"):
        text = doc.read_text(encoding="utf-8")
        for match in _PLAN_JARGON.finditer(text):
            problems.append(
                f"{doc.relative_to(ROOT)}: forbidden plan/workstream wording {match.group(0)!r}"
            )
    assert not problems, "Plan/jargon violations:\n" + "\n".join(problems)

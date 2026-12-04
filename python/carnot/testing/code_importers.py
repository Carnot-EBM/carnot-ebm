"""SCENARIO-REPORT-9755-IMPORTERS / SCENARIO-REPORT-9756-IMPORTERS: code consumers."""

from __future__ import annotations

import ast
from pathlib import Path


def code_importers(root: Path, owned: list[str], test: str) -> list[str]:
    """Inspect imports without treating historical artifact paths as executable code."""
    stems = {Path(path).stem for path in owned}
    consumers = []
    for base in ("python", "tests", "scripts"):
        for path in (root / base).rglob("*.py"):
            relative = str(path.relative_to(root))
            if relative in [*owned, test]:
                continue
            source = path.read_text(errors="replace")
            if not any(stem in source for stem in stems):
                continue
            try:
                tree = ast.parse(source)
            except SyntaxError:
                consumers.append(relative)
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import | ast.ImportFrom):
                    names = [alias.name for alias in node.names]
                    if isinstance(node, ast.ImportFrom):
                        names.append(node.module or "")
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name | ast.Attribute)
                    and (node.func.id if isinstance(node.func, ast.Name) else node.func.attr)
                    in ("__import__", "import_module")
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    names = [node.args[0].value]
                else:
                    continue
                if any(name.rsplit(".", 1)[-1] in stems for name in names):
                    consumers.append(relative)
                    break
    return sorted(consumers)

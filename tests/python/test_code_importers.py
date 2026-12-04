"""SCENARIO-REPORT-9755-IMPORTERS / SCENARIO-REPORT-9756-IMPORTERS."""

from pathlib import Path

from carnot.testing.code_importers import code_importers


def test_code_consumers_and_data_references(tmp_path: Path) -> None:
    """Keep real and malformed consumers while ignoring artifact-only references."""
    sources = {
        "python/owned.py": "import owned",
        "tests/test_owned.py": "import owned",
        "python/comment.py": "# owned is described here\npass\n",
        "python/artifact.py": 'path = "results/owned.json"\n',
        "python/irrelevant.py": "import unrelated\n",
        "python/unrelated_import.py": 'import unrelated\nlabel = "owned"\n',
        "python/direct.py": "import package.owned as alias\n",
        "python/from_module.py": "from package.owned import main\n",
        "python/from_package.py": "from package import owned as alias\n",
        "python/dynamic.py": '__import__("package.owned")\n',
        "scripts/dynamic.py": 'importlib.import_module("package.owned")\n',
        "scripts/no_argument.py": 'import_module()\nlabel = "owned"\n',
        "scripts/nonliteral.py": 'import_module(name)\nlabel = "owned"\n',
        "scripts/other_call.py": 'read("owned")\n',
        "tests/test_consumer.py": "from . import owned\n",
        "tests/test_broken.py": "import owned\nif\n",
    }
    for relative, source in sources.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    assert code_importers(tmp_path, ["python/owned.py"], "tests/test_owned.py") == sorted(
        [
            "python/direct.py",
            "python/from_module.py",
            "python/from_package.py",
            "python/dynamic.py",
            "scripts/dynamic.py",
            "tests/test_consumer.py",
            "tests/test_broken.py",
        ]
    )

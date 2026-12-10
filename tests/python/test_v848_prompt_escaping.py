"""SCENARIO-V848-CONTRACT-1: preserve escaped JSON without weakening prompt checks."""

import json

import pytest
import yaml

from carnot.reporting import v848_contract_evidence as e
from carnot.reporting.current_work_receipt import canonical_hash, sha256_file


def test_current_authority_pins():
    """REQ-V848-CONTRACT-1: pins and embedded YAML authenticate the current queue bytes."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    design = (e.ROOT / e.DESIGN).read_bytes()
    queue = (e.ROOT / e.ACTIVE).read_bytes()
    assert design.split(b"```yaml\n", 1)[1].split(b"```", 1)[0] == queue
    for name in (e.DESIGN, e.ACTIVE):
        assert config["pins"][name] == sha256_file(e.ROOT / name)
    assert all(row["passed"] for row in e.authority(design, queue, config))


@pytest.mark.parametrize("braces,valid", [(1, True), (2, True), (3, False)])
@pytest.mark.parametrize("unknown", [False, True])
def test_literal_prompt_escaping(braces, valid, unknown):
    """SCENARIO-V848-CONTRACT-1: raw/escaped literals pass; malformed prompts fail."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    obj = yaml.safe_load((e.ROOT / e.ACTIVE).read_bytes())
    literal = config["prompt_literals"][0]
    escaped = "{" + literal + "}"
    task = obj["tasks"][5]
    task["prompt"] = task["prompt"].replace(escaped, literal)
    task["prompt"] = task["prompt"].replace(literal, "{" * braces + literal[1:-1] + "}" * braces)
    if unknown:
        task["prompt"] += " {unknown}"
    config["task_hash"] = canonical_hash(obj["tasks"])
    queue = yaml.safe_dump(obj).encode()
    prefix = (e.ROOT / e.DESIGN).read_bytes().split(b"```yaml\n", 1)[0]
    rows = e.authority(prefix + b"```yaml\n" + queue + b"```\n", queue, config)
    assert all(row["passed"] for row in rows) is (valid and not unknown)

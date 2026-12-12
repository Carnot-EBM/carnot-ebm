"""SCENARIO-V853-CONTRACT-1: authenticate corrected prompts without double escaping."""

import json

import pytest
import yaml

from carnot.reporting import v853_contract_evidence as e
from carnot.reporting.current_work_receipt import canonical_hash, sha256_file


def test_current_authority_pins():
    """REQ-V853-CONTRACT-1: exact queue bytes, pins and task digest stay aligned."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    design = (e.ROOT / e.DESIGN).read_bytes()
    queue = (e.ROOT / e.ACTIVE).read_bytes()
    assert design.split(b"```yaml\n", 1)[1].split(b"```", 1)[0] == queue
    for name in (e.DESIGN, e.ACTIVE):
        assert config["pins"][name] == sha256_file(e.ROOT / name)
    assert config["task_hash"] == canonical_hash(yaml.safe_load(queue)["tasks"])
    assert all(row["passed"] for row in e.authority(design, queue, config))


@pytest.mark.parametrize("braces,valid", [(1, True), (2, True), (3, False)])
@pytest.mark.parametrize("unknown", [False, True])
def test_literal_prompt_escaping(braces, valid, unknown):
    """SCENARIO-V853-CONTRACT-1: reject malformed prompts independently of hashes."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    obj = yaml.safe_load((e.ROOT / e.ACTIVE).read_bytes())
    literal = config["prompt_literals"][0]
    task = obj["tasks"][2]
    task["prompt"] = task["prompt"].replace("{" + literal + "}", literal)
    task["prompt"] = task["prompt"].replace(literal, "{" * braces + literal[1:-1] + "}" * braces)
    if unknown:
        task["prompt"] += " {unknown}"
    config["task_hash"] = canonical_hash(obj["tasks"])
    queue = yaml.safe_dump(obj).encode()
    prefix = (e.ROOT / e.DESIGN).read_bytes().split(b"```yaml\n", 1)[0]
    rows = e.authority(prefix + b"```yaml\n" + queue + b"```\n", queue, config)
    assert all(row["passed"] for row in rows) is (valid and not unknown)

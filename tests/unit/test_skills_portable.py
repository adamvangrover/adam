import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
LINKS = sorted((ROOT / ".agents" / "skills").iterdir())


def _frontmatter(folder):
    text = (folder / "SKILL.md").read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{folder.name} has no frontmatter"
    return yaml.safe_load(text.split("---\n", 2)[1])


def test_every_skill_is_linked_for_every_agent():
    tracked = subprocess.run(["git", "ls-files", "*SKILL.md"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    skills = {(ROOT / path).parent.resolve() for path in tracked if not path.startswith("archive/")}
    for client in (".agents", ".claude"):
        assert {link.resolve() for link in (ROOT / client / "skills").iterdir()} == skills, client


@pytest.mark.parametrize("link", LINKS, ids=lambda link: link.name)
def test_skill_follows_the_agent_skills_format(link):
    meta = _frontmatter(link)
    assert meta["name"] == link.name and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", link.name) and len(link.name) <= 64
    assert 0 < len(meta["description"].strip()) <= 1024
    assert isinstance(meta.get("allowed-tools", ""), str)


def test_every_prompt_skill_exists_or_is_declared_external():
    prompts = yaml.safe_load((ROOT / "prompt_library/top50_adam_prompts.yaml").read_text(encoding="utf-8"))["prompts"]
    external = set(yaml.safe_load((ROOT / "skills/external.yaml").read_text(encoding="utf-8")))
    local = {link.name for link in LINKS}
    assert {name for prompt in prompts for name in prompt["skill_bindings"]} - local == external

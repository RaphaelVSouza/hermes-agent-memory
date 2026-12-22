import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement


@pytest.mark.parametrize(
    ("package", "minimum", "below_minimum", "next_major"),
    [
        ("openai", "2.24.0", "2.23.0", "3.0.0"),
        ("requests", "2.33.0", "2.32.0", "3.0.0"),
        ("botocore", "1.42.97", "1.42.96", "2.0.0"),
    ],
)
def test_dependency_bounds(package, minimum, below_minimum, next_major):
    project_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(project_path.read_text(encoding="utf-8"))["project"]
    requirements = {req.name: req for req in map(Requirement, project["dependencies"])}
    specifier = requirements[package].specifier
    assert minimum in specifier
    assert below_minimum not in specifier
    assert next_major not in specifier

from pathlib import Path

import pytest

from kumite.catalog import find_competition, load_catalog
from kumite.contracts import parse_gate_policy_bytes
from kumite.paths import CATALOG_CSV, TEMPLATE_DIR
from kumite.runs import QUALITY_GATE_MARKER
from kumite.scaffold import create_competition_dir
from kumite.storage import placement_of


def test_create_competition_dir_renders_templates(tmp_path: Path) -> None:
    competition = find_competition(load_catalog(CATALOG_CSV), 1)
    storage = tmp_path / "storage"

    target = create_competition_dir(competition, tmp_path / "competitions", TEMPLATE_DIR, storage)

    assert target == tmp_path / "competitions" / competition.dir_name
    # data と outputs は退避先に実体を持ち、コンペ側はリンク。
    for kind in ("data", "outputs"):
        assert placement_of(target / kind) == "link"
        assert (storage / competition.dir_name / kind).is_dir()
    readme = (target / "README.md").read_text(encoding="utf-8")
    assert competition.title in readme
    assert competition.url in readme
    assert "$" not in readme
    for name in ("src", "notebooks", "data", "outputs"):
        assert (target / name).is_dir()
    marker = target / QUALITY_GATE_MARKER
    assert marker.is_file()
    policy = parse_gate_policy_bytes(marker.read_bytes())
    assert policy.version == 3
    assert policy.task_family == "unconfirmed"
    assert policy.not_applicable == {}
    assert "未確認の初期値" in marker.read_text(encoding="utf-8")


def test_create_competition_dir_refuses_to_overwrite(tmp_path: Path) -> None:
    competition = find_competition(load_catalog(CATALOG_CSV), 1)
    competitions = tmp_path / "competitions"
    storage = tmp_path / "storage"
    create_competition_dir(competition, competitions, TEMPLATE_DIR, storage)

    with pytest.raises(FileExistsError):
        create_competition_dir(competition, competitions, TEMPLATE_DIR, storage)

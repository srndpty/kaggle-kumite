import pytest

from kumite.catalog import find_competition, load_catalog
from kumite.paths import CATALOG_CSV


def test_catalog_has_100_unique_competitions() -> None:
    catalog = load_catalog(CATALOG_CSV)

    assert [c.number for c in catalog] == list(range(1, 101))
    assert len({c.slug for c in catalog}) == 100
    assert all(c.url.endswith(f"/competitions/{c.slug}") for c in catalog)


def test_dir_name_is_zero_padded_number_and_slug() -> None:
    first = find_competition(load_catalog(CATALOG_CSV), 1)

    assert first.dir_name == "001-otto-group-product-classification-challenge"


def test_find_competition_rejects_unknown_number() -> None:
    with pytest.raises(LookupError):
        find_competition(load_catalog(CATALOG_CSV), 101)


def test_replacement_preserves_p0_and_counts_each_slot_once() -> None:
    root = CATALOG_CSV.parents[1]
    catalog = load_catalog(CATALOG_CSV)
    progress = (root / "PROGRESS.md").read_text(encoding="utf-8").splitlines()
    for number, old, new, evidence in (
        (
            18,
            "data-science-bowl-2019",
            "mercari-price-suggestion-challenge",
            ("train_labels.csv", "HTTP 404", "ダミー採点は未確認"),
        ),
        (
            61,
            "planet-understanding-the-amazon-from-space",
            "statoil-iceberg-classifier-challenge",
            ("0.30307", "0.30000", "train-jpg.tar.7z", "HTTP 404"),
        ),
    ):
        directory = root / "competitions" / f"{number:03d}-{old}"
        legacy = (directory / "README.md").read_text(encoding="utf-8")
        assert "P0 の確認結果" in legacy and all(item in legacy for item in evidence)
        assert [c.slug for c in catalog if c.number == number] == [new]
        assert all(c.slug != old for c in catalog)
        rows = [row for row in progress if row.startswith(f"| {number:03d} |")]
        assert len(rows) == 1 and old not in rows[0].split(" | ")[1]
        assert f"competitions/{directory.name}/README.md" in rows[0]
    assert (directory / "src/dummy.py").is_file()

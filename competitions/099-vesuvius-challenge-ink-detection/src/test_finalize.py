"""選定の照合失敗時に隔離ラベルの取得へ進まない。"""

import finalize
import pytest


def test_failed_selection_blocks_holdout_label_access(tmp_path, monkeypatch):
    class FakeCV:
        def __init__(self, _):
            pass

        def assess(self, *_):
            pytest.fail("この対照では OOF の照合以前に拒否する")

    def fail(*_):
        raise ValueError("selection mismatch")

    monkeypatch.setattr(finalize, "CVData", FakeCV)
    monkeypatch.setattr(finalize, "cv_sources", lambda *_: ())
    monkeypatch.setattr(finalize, "load_plan", lambda *_: None)
    monkeypatch.setattr(finalize, "verify_selection", fail)
    monkeypatch.setattr(
        finalize, "official_label_digest", lambda: pytest.fail("隔離教師画像へのアクセス")
    )
    with pytest.raises(ValueError, match="selection mismatch"):
        finalize.execute(tmp_path / "plan.json", tmp_path / "selection.json", verify_only=False)


def test_checkpoint_validator_returns_observed_digest(tmp_path):
    import torch

    from kumite.provenance import file_sha256

    path = tmp_path / "weights.pt"
    torch.save({"weight": torch.ones((1,))}, path)
    assert finalize.validate_checkpoint(path) == {"checkpoint": file_sha256(path)}
    torch.save({"weight": torch.full((1,), torch.inf)}, path)
    with pytest.raises(ValueError, match="スキーマ"):
        finalize.validate_checkpoint(path)

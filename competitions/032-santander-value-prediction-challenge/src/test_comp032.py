"""#032 P0〜P2 のテスト。正解の構造が分かっている合成データを使う。"""

import tomllib
from dataclasses import dataclass, replace

import numpy as np
import pytest
from data import COMPETITION_DIR, Dataset, check_submission_ids, parse_dataset, read_verified
from evaluation import check_selection_contract, evaluate_oof, weighted_rmsle
from fold_state import FoldState, fit_state, informative_columns
from invariants import (
    build_structure,
    check_states_label_independent,
    check_structure_label_free,
    check_used_states,
    fit_boundaries,
    fit_on_rows,
)
from metric import rmsle, rmsle_log
from postprocess import check_raw_log, clip_log, replace_recovered, to_target_scale
from scored_rows import unrecovered_share
from split import (
    build_folds,
    build_inner,
    build_splits,
    check_group_disjoint,
    check_inner,
    check_outer,
)
from structure import Structure, exact_links, recover_structure
from target_link import TargetLocation, check_locations_agree, recover_targets

from kumite.crossfit import Split

WIDTH, N_SERIES, AHEAD, TARGET_SERIES = 40, 12, 2, 3
LOCATION = TargetLocation(series=0, position=3, support=1, rows=1, chains=1, match=1.0)


@dataclass(frozen=True)
class Synthetic:
    data: Dataset
    order: np.ndarray  # 正しい (系列, 時刻) → 列番号
    customer: np.ndarray  # train、test の順
    start: np.ndarray


def make_synthetic(seed: int = 0) -> Synthetic:
    """顧客ごとの長い系列を、開始時刻をずらした窓で切り出す。列の並びは混ぜる。"""
    rng = np.random.default_rng(seed)
    n_customer, per_customer, span = 30, 14, WIDTH + 24
    noise = 25
    column = rng.permutation(N_SERIES * WIDTH + noise)
    order = column[: N_SERIES * WIDTH].reshape(N_SERIES, WIDTH)
    rows: list[np.ndarray] = []
    target: list[float] = []
    customer: list[int] = []
    starts: list[int] = []
    for c in range(n_customer):
        amount = np.round(rng.lognormal(10, 1, (N_SERIES, span)), 2)
        series = np.where(rng.random((N_SERIES, span)) < 0.12, amount, 0.0)
        series[TARGET_SERIES] = amount[TARGET_SERIES]  # target は必ず正
        begin = int(rng.integers(0, 5))
        for start in range(begin, begin + per_customer):
            row = np.zeros(len(column))
            row[order] = series[:, start : start + WIDTH]
            extra = np.round(rng.random(noise) * 100, 2)
            row[column[N_SERIES * WIDTH :]] = np.where(rng.random(noise) < 0.1, extra, 0.0)
            rows.append(row)
            target.append(float(series[TARGET_SERIES, start + WIDTH - 1 + AHEAD]))
            customer.append(c)
            starts.append(start)
    x, y = np.array(rows), np.array(target)
    owner, start_at = np.array(customer), np.array(starts)
    train = np.flatnonzero(owner < 22)
    test = np.flatnonzero(owner >= 22)
    shuffled = np.concatenate([rng.permutation(train), rng.permutation(test)])
    n = len(train)
    data = Dataset(
        train_x=x[shuffled[:n]],
        y=y[shuffled[:n]],
        test_x=x[shuffled[n:]],
        train_ids=np.array([f"a{i}" for i in range(n)]),
        test_ids=np.array([f"b{i}" for i in range(len(test))]),
        sample_ids=np.array([f"b{i}" for i in range(len(test))]),
        columns=tuple(f"c{i}" for i in range(x.shape[1])),
        data_hash="a" * 64,
    )
    return Synthetic(data, order, owner[shuffled], start_at[shuffled])


@pytest.fixture(scope="module")
def synthetic() -> Synthetic:
    return make_synthetic()


@pytest.fixture(scope="module")
def structure(synthetic: Synthetic) -> Structure:
    return build_structure(synthetic.data)


# --- 構造の復元 ---


def test_structure_matches_known_answer(synthetic: Synthetic, structure: Structure) -> None:
    truth = {tuple(s) for s in synthetic.order.tolist()}
    found = {tuple(s) for s in structure.order.tolist()}
    mirrored = {s[::-1] for s in found}
    assert found == truth or mirrored == truth
    # 全ての行対のずれ幅が、開始時刻の差と一致する
    a, b, k = structure.links.T
    assert (synthetic.customer[a] == synthetic.customer[b]).all()
    assert (np.abs(synthetic.start[a] - synthetic.start[b]) == k).all()
    pairs = np.unique(np.stack([structure.chain, synthetic.customer]), axis=1)
    assert pairs.shape[1] == len(np.unique(synthetic.customer)) == len(np.unique(structure.chain))


def test_shuffled_rows_have_no_structure(synthetic: Synthetic) -> None:
    x = np.random.default_rng(1).permuted(synthetic.data.all_features(), axis=0)
    null = recover_structure(x)
    assert null.order.size == 0
    assert len(null.links) == 0
    assert len(np.unique(null.chain)) == len(x)


def test_exact_links_reject_one_changed_cell(synthetic: Synthetic, structure: Structure) -> None:
    x = synthetic.data.all_features()
    a, b, k = structure.links[structure.links[:, 2] == 1][0]
    x[a, structure.order[0, 5]] += 1.0
    links = exact_links(x, structure.order, np.array([a, b]))
    assert [a, b, k] not in links.tolist()


def test_target_is_recovered_on_unseen_rows(synthetic: Synthetic, structure: Structure) -> None:
    data = synthetic.data
    for train_idx, valid_idx in build_splits(data.y, structure.chain[: data.n_train]):
        state = fit_on_rows(data.all_features(), structure, data.y, train_idx)
        location, value = state.location, state.recovered
        assert location.match == 1.0
        assert location.support > location.rows > location.chains > 1
        assert location.position in (WIDTH - 1 + AHEAD, -AHEAD)
        known = ~np.isnan(value[valid_idx])
        assert known.mean() > 0.5
        np.testing.assert_array_equal(value[valid_idx][known], data.y[valid_idx][known])


def test_conflicting_partners_are_not_used() -> None:
    order = np.arange(6)[None, :]
    x = np.zeros((3, 6))
    x[1, 5], x[2, 4] = 7.0, 8.0
    links = np.array([[0, 1, 2], [0, 2, 1]])

    def first(links: np.ndarray) -> float:
        s = Structure(order, links, np.zeros(3, dtype=np.int64))
        return float(recover_targets(x, s, LOCATION)[0])

    assert first(links[:1]) == 7.0
    assert first(links[1:]) == 8.0
    assert np.isnan(first(links))


# --- 分割とラベル独立性（正常対照と異常対照） ---


def test_split_keeps_chains_and_rejects_row_split(
    synthetic: Synthetic, structure: Structure
) -> None:
    n = synthetic.data.n_train
    chain = structure.chain[:n]
    check_group_disjoint(chain, build_folds(synthetic.data.y, chain))
    with pytest.raises(ValueError, match="複数の fold"):
        check_group_disjoint(chain, np.arange(n) % 5)


def test_inner_split_is_inside_outer_train(synthetic: Synthetic, structure: Structure) -> None:
    y, chain = synthetic.data.y, structure.chain[: synthetic.data.n_train]
    outer = build_splits(y, chain)[0]
    fit, stop = build_inner(y[outer[0]], chain, outer[0])
    check_inner((fit, stop), outer, chain)
    with pytest.raises(ValueError, match="外側の学習行と一致"):
        check_inner((fit, outer[1]), outer, chain)
    with pytest.raises(ValueError, match="同じ鎖"):
        check_inner((outer[0][::2], outer[0][1::2]), outer, chain)
    with pytest.raises(ValueError, match="だけを渡して"):
        build_inner(y, chain, outer[0])


def test_structure_check_detects_label_use(synthetic: Synthetic, structure: Structure) -> None:
    data = synthetic.data
    check_structure_label_free(data, structure)

    def leaky(d: Dataset) -> Structure:
        s = build_structure(d)
        return replace(s, chain=np.argsort(np.append(d.y, np.zeros(len(d.test_x)))))

    with pytest.raises(ValueError, match="target に依存"):
        check_structure_label_free(data, leaky(data), leaky)


Boundaries = tuple[list[Split], list[Split], dict[str, np.ndarray]]


@pytest.fixture(scope="module")
def boundaries(synthetic: Synthetic, structure: Structure) -> Boundaries:
    y, chain = synthetic.data.y, structure.chain[: synthetic.data.n_train]
    splits = build_splits(y, chain)
    inners = [build_inner(y[train], chain, train) for train, _ in splits]
    return splits, inners, fit_boundaries(splits, inners)


def test_state_check_detects_hidden_labels(
    synthetic: Synthetic, structure: Structure, boundaries: Boundaries
) -> None:
    y, x = synthetic.data.y, synthetic.data.all_features()
    splits, _, rows = boundaries
    states = check_states_label_independent(x, structure, y, rows)
    assert len(states.states) == len(states.hashes) == 10

    def fit_on_all(x: np.ndarray, s: Structure, y: np.ndarray, rows: np.ndarray) -> FoldState:
        return replace(fit_state(x, s, np.arange(len(y)), y), rows=rows)

    def read_label(x: np.ndarray, s: Structure, y: np.ndarray, rows: np.ndarray) -> FoldState:
        state = fit_state(x, s, rows, y[rows])
        return replace(state, recovered=np.concatenate([y, state.recovered[len(y) :]]))

    def fit_on_outer(x: np.ndarray, s: Structure, y: np.ndarray, rows: np.ndarray) -> FoldState:
        # 内側の stop 行の target まで使って位置を決めてしまう実装
        outer = next(train for train, _ in splits if np.isin(rows, train).all())
        return replace(fit_state(x, s, outer, y[outer]), rows=rows)

    for leaky in (fit_on_all, read_label):
        with pytest.raises(ValueError, match="fit の行以外の target に依存"):
            check_states_label_independent(x, structure, y, rows, leaky)
    inner_only = {k: v for k, v in rows.items() if k.endswith("inner_fit")}
    with pytest.raises(ValueError, match=r"fold0/inner_fit: .*依存"):
        check_states_label_independent(x, structure, y, inner_only, fit_on_outer)


def test_used_state_must_be_the_checked_state(
    synthetic: Synthetic, structure: Structure, boundaries: Boundaries
) -> None:
    y, x = synthetic.data.y, synthetic.data.all_features()
    _, _, rows = boundaries
    first = {k: v for k, v in rows.items() if k.startswith("fold0/")}
    checked = check_states_label_independent(x, structure, y, first)
    states, hashes = checked.states, checked.hashes
    check_used_states(hashes, {k: fit_on_rows(x, structure, y, v) for k, v in first.items()})
    # 内側の学習に、外側の学習行で fit した状態を使い回した場合
    outer = states["fold0/outer_train"]
    for used in (
        {**states, "fold0/inner_fit": outer},
        {**states, "fold0/outer_train": replace(outer, columns=outer.columns[1:])},
        {"fold0/inner_fit": states["fold0/inner_fit"]},
    ):
        with pytest.raises(ValueError, match="検査した時点と違います"):
            check_used_states(hashes, used)


def test_shared_state_cannot_change_after_the_check(
    synthetic: Synthetic, structure: Structure, boundaries: Boundaries
) -> None:
    y, x = synthetic.data.y, synthetic.data.all_features()
    rows = boundaries[2]["fold0/inner_fit"].copy()
    checked = check_states_label_independent(x, structure, y, {"fold0/inner_fit": rows})
    used = dict(checked.states)  # 検査した状態と同じオブジェクトを学習に渡す
    state = used["fold0/inner_fit"]
    rows[0] = 0 if rows[0] else 1  # 呼び出し側の配列を変えても、状態は変わらない
    check_used_states(checked.hashes, used)
    for array in (state.rows, state.columns, state.recovered):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 99
    state.columns.setflags(write=True)  # 読み取り専用を外して変えた場合も、照合で見つける
    state.columns[0] = 99
    with pytest.raises(ValueError, match="検査した時点と違います"):
        check_used_states(checked.hashes, used)


def test_columns_are_fit_on_given_rows() -> None:
    x = np.array([[1.0, 0.0, 0.0, 5.0], [1.0, 2.0, 2.0, 5.0], [1.0, 3.0, 4.0, 6.0]])
    assert informative_columns(x[:2]).tolist() == [1]
    assert informative_columns(x).tolist() == [1, 2, 3]


def test_state_is_not_fit_without_a_location(synthetic: Synthetic, structure: Structure) -> None:
    data = synthetic.data
    noise = np.random.default_rng(3).uniform(1e8, 2e8, data.n_train)
    with pytest.raises(ValueError, match="位置を決められません"):
        fit_state(data.all_features(), structure, np.arange(data.n_train), noise)


def test_fold_locations_must_agree() -> None:
    same = replace(LOCATION, support=9, match=0.95)
    assert check_locations_agree({0: LOCATION, 1: same}, 2)["position"] == 3
    for other in (replace(LOCATION, series=1), replace(LOCATION, position=-2)):
        with pytest.raises(ValueError, match="位置が違います"):
            check_locations_agree({0: LOCATION, 1: LOCATION, 2: other}, 3)
    for incomplete in ({}, {0: LOCATION}, {0: LOCATION, 2: LOCATION}):
        with pytest.raises(ValueError, match="そろっていません"):
            check_locations_agree(incomplete, 2)


def test_degenerate_splits_are_rejected() -> None:
    chain = np.repeat(np.arange(10), 2)
    folds = chain % 5
    splits: list[Split] = [
        (np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(5)
    ]
    check_group_disjoint(chain, folds)
    check_outer(splits, chain)
    for bad in (np.zeros(20, dtype=int), chain % 4, folds + 1, folds.astype(float)):
        with pytest.raises(ValueError, match="fold"):
            check_group_disjoint(chain, bad)

    train, valid = splits[0]
    empty = np.array([], dtype=int)
    for bad_split, message in (
        ((train, empty), "空でない"),
        ((train[1:], valid), "網羅"),
        ((train, valid[1:]), "網羅"),
        ((np.append(train, valid[0]), valid), "重なって"),
        ((np.append(train, train[0]), valid), "重複"),
        ((np.append(train, 99), valid), "範囲外"),
    ):
        with pytest.raises(ValueError, match=message):
            check_outer([bad_split, *splits[1:]], chain)

    fit, stop = train[chain[train] != 1], train[chain[train] == 1]
    check_inner((fit, stop), splits[0], chain)
    for bad_inner, message in (
        ((train, empty), "空でない"),
        ((empty, train), "空でない"),
        ((fit.astype(float), stop), "整数"),
        ((np.append(fit, fit[0]), stop), "重複"),
    ):
        with pytest.raises(ValueError, match=message):
            check_inner(bad_inner, splits[0], chain)


# --- 選定契約 ---


def selection_case() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, str]]:
    """A は復元できない行に強く、B は復元できる行に強い。Ar・Br は置換後。"""
    y = np.full(100, 1e6)
    known = np.arange(100) < 83
    truth = np.log1p(y)
    raw = {
        "A": truth + np.where(known, 0.8, 1.0),
        "B": truth + np.where(known, 0.0, 1.4),
    }
    recovered = np.where(known, y, np.nan)
    replaced = {f"{k}r": replace_recovered(v, recovered) for k, v in raw.items()}
    return y, known, {**replaced, **raw}, {"Ar": "A", "Br": "B"}


def test_selection_follows_unrecovered_rows() -> None:
    y, known, oof, parents = selection_case()
    pooled = {k: rmsle_log(y, v) for k, v in oof.items()}
    # 置換前どうし、または片方だけ置換した pooled では、復元できない行に弱い B が勝ってしまう
    assert pooled["B"] < pooled["A"]
    assert min(pooled, key=lambda k: pooled[k]) == "Ar"
    order = ["Br", "Ar", "B", "A"]
    result = check_selection_contract(y, oof, known, order, parents, 0.005, "Ar")
    assert result["unrecovered_rmsle"] == pytest.approx({"Ar": 1.0, "Br": 1.4})
    assert result["unrecovered_tolerance"] == pytest.approx(0.005 / np.sqrt(0.17))
    with pytest.raises(ValueError, match="勝者"):
        check_selection_contract(y, oof, known, order, parents, 0.005, "Br")
    # 許容差の中なら、どちらの尺度でも前の候補を採る
    check_selection_contract(y, oof, known, order, parents, 0.2, "Br")


def test_selection_contract_checks_its_premises() -> None:
    y, known, oof, parents = selection_case()
    order = ["Ar", "Br", "A", "B"]
    shifted = {**oof, "Ar": oof["Ar"] + 0.01 * known}
    with pytest.raises(ValueError, match="0 とみなせません"):
        check_selection_contract(y, shifted, known, order, parents, 0.005, "Ar")
    changed = {**oof, "Ar": oof["Ar"] - 0.5 * ~known}
    with pytest.raises(ValueError, match="予測を変えて"):
        check_selection_contract(y, changed, known, order, parents, 0.005, "Ar")
    with pytest.raises(ValueError, match="前に並べて"):
        check_selection_contract(y, oof, known, ["A", "Ar", "B", "Br"], parents, 0.005, "Ar")
    without = {k: v for k, v in oof.items() if k != "Ar"}
    with pytest.raises(ValueError, match="ちょうど 1 つ"):
        check_selection_contract(y, without, known, ["Br", "A", "B"], {"Br": "B"}, 0.005, "Br")


def test_evaluation_reports_every_axis() -> None:
    y, known, oof, _ = selection_case()
    result = evaluate_oof(y, oof["A"], known, np.arange(100) % 5, {"train": 0.83, "test": 0.15})
    assert result["recovered_rows"] == pytest.approx(0.8)
    assert result["unrecovered_rows"] == pytest.approx(1.0)
    assert result["unrecovered_rows_by_fold"] == pytest.approx([1.0] * 5)
    assert result["n_unrecovered"] == 17
    weighted = result["weighted"]
    assert isinstance(weighted, dict)
    assert weighted["train"] == pytest.approx(result["pooled"])
    assert weighted["test"] == pytest.approx(np.sqrt(0.15 * 0.64 + 0.85))
    with pytest.raises(ValueError, match="割合"):
        weighted_rmsle(0.0, 1.0, 1.5)


@pytest.mark.parametrize("plan_file", ["selection.toml", "selection-p6.toml"])
def test_selection_plan_satisfies_the_contract(plan_file: str) -> None:
    plan = tomllib.loads((COMPETITION_DIR / plan_file).read_text(encoding="utf-8"))
    parents = {k: v["parent"] for k, v in plan["recipes"].items() if "parent" in v}
    replaced = [c for c in plan["candidates"] if c in parents]
    learners = [c for c in plan["candidates"] if c not in parents]
    assert plan["candidates"] == replaced + learners
    assert [parents[c] for c in replaced] == learners
    assert set(plan["candidates"]) == set(plan["recipes"])


# --- データと指標 ---


def test_rmsle_equals_rmse_in_log_space() -> None:
    y, pred = np.array([1.0, 10.0, 1e6]), np.array([3.0, 10.0, 5e5])
    expected = np.sqrt((np.log(4 / 2) ** 2 + np.log(1000001 / 500001) ** 2) / 3)
    assert rmsle(y, pred) == pytest.approx(expected)
    assert rmsle_log(y, np.log1p(pred)) == pytest.approx(expected)
    with pytest.raises(ValueError, match="負の値"):
        rmsle(y, -pred)
    with pytest.raises(ValueError, match="NaN"):
        rmsle_log(y, np.array([1.0, np.nan, 2.0]))
    with pytest.raises(ValueError, match="負の値"):
        rmsle_log(np.array([-0.5]), np.array([0.0]))
    with pytest.raises(ValueError, match="負の値"):
        rmsle_log(np.array([1.0]), np.array([-0.1]))


def test_postprocess_boundaries() -> None:
    raw = np.array([-0.2, 3.0, 5.0])
    check_raw_log(raw, 3)
    final = replace_recovered(clip_log(raw), np.array([np.nan, np.nan, 9.0]))
    assert to_target_scale(final) == pytest.approx([0.0, np.expm1(3.0), 9.0])
    for bad, message in (
        (np.array([1.0, np.nan]), "NaN"),
        (np.array([1.0]), "形状"),
        (np.array([1.0, 1000.0]), "桁あふれ"),
    ):
        with pytest.raises(ValueError, match=message):
            check_raw_log(bad, 2)
    with pytest.raises(ValueError, match="下限"):
        to_target_scale(raw)


TRAIN, TEST = b"ID,target,a,b\nr1,5.0,0,1.25\n", b"ID,a,b\nt1,0,2\nt2,3,0\n"


def test_parse_dataset_checks_ids_and_columns() -> None:
    data = parse_dataset(TRAIN, TEST, b"ID,target\nt1,0\nt2,0\n", "h")
    assert data.columns == ("a", "b") and data.train_x.tolist() == [[0.0, 1.25]]
    with pytest.raises(ValueError, match="並び"):
        parse_dataset(TRAIN, TEST, b"ID,target\nt2,0\nt1,0\n", "h")
    with pytest.raises(ValueError, match="test の列"):
        parse_dataset(TRAIN, TEST.replace(b"a,b", b"b,a"), b"ID,target\nt1,0\nt2,0\n", "h")
    with pytest.raises(ValueError, match="重複"):
        check_submission_ids(np.array(["t", "t"]), np.array(["t", "t"]))


def test_read_verified_rejects_changed_file(tmp_path) -> None:
    path = tmp_path / "train.csv"
    path.write_bytes(TRAIN)
    with pytest.raises(ValueError, match="SHA-256"):
        read_verified(path, "0" * 64)


def test_unrecovered_share_is_solved_from_two_scores() -> None:
    a, b, share = 1.3, 1.5, 0.2
    raw, replaced = np.sqrt(0.8 * a**2 + share * b**2), np.sqrt(share) * b
    assert unrecovered_share(raw, replaced, b / a) == pytest.approx(share)

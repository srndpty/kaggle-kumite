"""#098 leash-BELKA の分子表現・特徴量変換。

比較対象の分子表現:
1. `bb_ecfp4`: ビルディングブロック単位の ECFP4（BB1: 1024 bit + BB2/BB3 対称和: 1024 次元 = 計 2048 次元）
2. `mol_ecfp4`: 完成分子 `molecule_smiles` の 1024-bit ECFP4（結合部周辺の局所化学環境を含む）
3. `smiles_seq`: 固定長 144 の SMILES 文字トークン列（1D-CNN / 系列モデル用）
4. `mol_graph`: RDKit 分子グラフ（原子ノード特徴 18 次元 + 結合エッジ特徴 6 次元、MPNN / GNN 用）

いずれの表現も目的変数 `y` を使用しないため、ラベル独立性（`feature_label_independence`）を厳密に満たす。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from prepare import BelkaDataset, decode_smiles_row
from rdkit import Chem

FeatureMode = Literal["bb_ecfp4", "mol_ecfp4", "smiles_seq", "mol_graph"]

# 分子グラフの原子・結合特徴量定義
ATOM_SYMBOLS: tuple[str, ...] = ("C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Dy")
ATOM_SYM_TO_IDX: dict[str, int] = {sym: i for i, sym in enumerate(ATOM_SYMBOLS)}
ATOM_FEAT_DIM = (
    len(ATOM_SYMBOLS) + 1 + 6
)  # one-hot(11+other) + degree,charge,H,aromatic,ring,hyb = 18

BOND_TYPES: tuple[Chem.rdchem.BondType, ...] = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)
BOND_TYPE_TO_IDX: dict[Chem.rdchem.BondType, int] = {bt: i for i, bt in enumerate(BOND_TYPES)}
BOND_FEAT_DIM = len(BOND_TYPES) + 2  # one-hot(4) + conjugated + in_ring = 6


def unpack_ecfp4(packed: np.ndarray) -> np.ndarray:
    """packed uint8 (N, 128) を float32 (N, 1024) に展開する。"""
    return np.unpackbits(packed, axis=1).astype(np.float32)


def build_bb_ecfp4_matrix(
    bb_idx: np.ndarray,
    bb1_ecfp4: np.ndarray,
    bb23_ecfp4: np.ndarray,
) -> np.ndarray:
    """BB1 の 1024-bit と BB2+BB3 の対称和（0/1/2）1024 次元を連結した (N, 2048) float32 を返す。"""
    b1 = np.unpackbits(bb1_ecfp4[bb_idx[:, 0]], axis=1).astype(np.float32)
    b2 = np.unpackbits(bb23_ecfp4[bb_idx[:, 1]], axis=1).astype(np.float32)
    b3 = np.unpackbits(bb23_ecfp4[bb_idx[:, 2]], axis=1).astype(np.float32)
    b23_sym = b2 + b3
    return np.concatenate([b1, b23_sym], axis=1)


def extract_tabular_features(
    dataset: BelkaDataset,
    indices: np.ndarray,
    mode: FeatureMode,
    *,
    is_test: bool = False,
) -> np.ndarray:
    """指定インデックスの分子に対する特徴行列を返す（ラベル非依存）。"""
    if mode == "bb_ecfp4":
        bb_idx = dataset.test_bb_idx[indices] if is_test else dataset.train_bb_idx[indices]
        return build_bb_ecfp4_matrix(bb_idx, dataset.bb1_ecfp4, dataset.bb23_ecfp4)
    if mode == "mol_ecfp4":
        packed = dataset.test_ecfp4[indices] if is_test else dataset.train_ecfp4[indices]
        return unpack_ecfp4(packed)
    if mode == "smiles_seq":
        toks = dataset.test_smiles_tok[indices] if is_test else dataset.train_smiles_tok[indices]
        return toks.astype(np.int64)
    raise ValueError(f"表形式・系列特徴としては未対応のモードです: {mode!r}")


def label_independent_feature_fn(
    dataset: BelkaDataset,
    mode: FeatureMode,
) -> Any:
    """`kumite.checks.check_label_independence` に渡す特徴生成関数を返す。"""

    def _transform(
        train_idx: np.ndarray,
        _y_train: np.ndarray,
        eval_idx: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if mode == "mol_graph":
            # グラフ特徴も SMILES トークンからの決定論的変換であり、検証用に代表統計を返す
            tr_tok = dataset.train_smiles_tok[train_idx]
            tr_len = dataset.train_smiles_len[train_idx]
            ev_tok = dataset.train_smiles_tok[eval_idx]
            ev_len = dataset.train_smiles_len[eval_idx]
            tr_feat = np.vstack(
                [
                    graph_summary_vector(decode_smiles_row(tr_tok[i], int(tr_len[i])))
                    for i in range(len(train_idx))
                ]
            )
            ev_feat = np.vstack(
                [
                    graph_summary_vector(decode_smiles_row(ev_tok[i], int(ev_len[i])))
                    for i in range(len(eval_idx))
                ]
            )
            return tr_feat, ev_feat
        return (
            extract_tabular_features(dataset, train_idx, mode, is_test=False).astype(np.float64),
            extract_tabular_features(dataset, eval_idx, mode, is_test=False).astype(np.float64),
        )

    return _transform


@dataclass(frozen=True)
class MolGraphBatch:
    """バッチ化された分子グラフ（PyTorch Geometric 依存なしの標準配列表現）。"""

    node_x: np.ndarray  # (total_nodes, ATOM_FEAT_DIM) float32
    edge_src: np.ndarray  # (total_edges,) int64
    edge_dst: np.ndarray  # (total_edges,) int64
    edge_attr: np.ndarray  # (total_edges, BOND_FEAT_DIM) float32
    batch_idx: np.ndarray  # (total_nodes,) int64
    num_graphs: int


def smiles_to_graph(smiles: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """1 分子の SMILES を (node_x, edge_src, edge_dst, edge_attr) に変換する。"""
    mol: Any = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit が SMILES を解釈できませんでした: {smiles!r}")
    n_atoms = int(mol.GetNumAtoms())
    node_x = np.zeros((n_atoms, ATOM_FEAT_DIM), dtype=np.float32)
    for i in range(n_atoms):
        atom = mol.GetAtomWithIdx(i)
        sym = atom.GetSymbol()
        sym_idx = ATOM_SYM_TO_IDX.get(sym, len(ATOM_SYMBOLS))
        node_x[i, sym_idx] = 1.0
        base = len(ATOM_SYMBOLS) + 1
        node_x[i, base + 0] = min(float(atom.GetDegree()), 6.0) / 6.0
        node_x[i, base + 1] = float(np.clip(atom.GetFormalCharge(), -2, 2)) / 2.0
        node_x[i, base + 2] = min(float(atom.GetTotalNumHs()), 4.0) / 4.0
        node_x[i, base + 3] = 1.0 if atom.GetIsAromatic() else 0.0
        node_x[i, base + 4] = 1.0 if atom.IsInRing() else 0.0
        hyb = int(atom.GetHybridization())
        node_x[i, base + 5] = min(float(hyb), 6.0) / 6.0

    src_list: list[int] = []
    dst_list: list[int] = []
    attr_list: list[np.ndarray] = []
    for bond in mol.GetBonds():
        u = int(bond.GetBeginAtomIdx())
        v = int(bond.GetEndAtomIdx())
        bf = np.zeros(BOND_FEAT_DIM, dtype=np.float32)
        bt_idx = BOND_TYPE_TO_IDX.get(bond.GetBondType())
        if bt_idx is not None:
            bf[bt_idx] = 1.0
        bf[4] = 1.0 if bond.GetIsConjugated() else 0.0
        bf[5] = 1.0 if bond.IsInRing() else 0.0
        src_list.extend((u, v))
        dst_list.extend((v, u))
        attr_list.extend((bf, bf))

    if src_list:
        edge_src = np.asarray(src_list, dtype=np.int64)
        edge_dst = np.asarray(dst_list, dtype=np.int64)
        edge_attr = np.vstack(attr_list).astype(np.float32)
    else:
        edge_src = np.zeros(0, dtype=np.int64)
        edge_dst = np.zeros(0, dtype=np.int64)
        edge_attr = np.zeros((0, BOND_FEAT_DIM), dtype=np.float32)
    return node_x, edge_src, edge_dst, edge_attr


def collate_smiles_graphs(smiles_list: list[str]) -> MolGraphBatch:
    """SMILES リストからバッチ化された分子グラフを構築する。"""
    nodes_parts: list[np.ndarray] = []
    src_parts: list[np.ndarray] = []
    dst_parts: list[np.ndarray] = []
    attr_parts: list[np.ndarray] = []
    batch_parts: list[np.ndarray] = []
    offset = 0
    for g_idx, s in enumerate(smiles_list):
        nx, es, ed, ea = smiles_to_graph(s)
        n = nx.shape[0]
        nodes_parts.append(nx)
        if es.size > 0:
            src_parts.append(es + offset)
            dst_parts.append(ed + offset)
            attr_parts.append(ea)
        batch_parts.append(np.full(n, g_idx, dtype=np.int64))
        offset += n

    return MolGraphBatch(
        node_x=np.vstack(nodes_parts),
        edge_src=np.concatenate(src_parts) if src_parts else np.zeros(0, dtype=np.int64),
        edge_dst=np.concatenate(dst_parts) if dst_parts else np.zeros(0, dtype=np.int64),
        edge_attr=np.vstack(attr_parts)
        if attr_parts
        else np.zeros((0, BOND_FEAT_DIM), dtype=np.float32),
        batch_idx=np.concatenate(batch_parts),
        num_graphs=len(smiles_list),
    )


def graph_summary_vector(smiles: str) -> np.ndarray:
    """ラベル独立性検査用の決定論的グラフ要約ベクトルを返す。"""
    nx, es, _, ea = smiles_to_graph(smiles)
    node_mean = nx.mean(axis=0)
    edge_mean = ea.mean(axis=0) if ea.shape[0] > 0 else np.zeros(BOND_FEAT_DIM, dtype=np.float32)
    return np.concatenate(
        [
            np.array([float(nx.shape[0]), float(es.size)], dtype=np.float64),
            node_mean.astype(np.float64),
            edge_mean.astype(np.float64),
        ]
    )

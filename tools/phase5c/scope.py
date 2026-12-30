"""review-02 の文案テーマと各観測群で実施した操作を分離する。"""

from typing import Any

# 全体のテーマでは特定できない処理だけを掲載文案から限定する。
OPERATIONS = {
    "F02-C019": "分割別の店舗統計追加",
    "F02-C024": "分割別の特徴比較",
    "F12-C080": "操作保留",
    "F07-C001": "単一モデルと4平均",
    "F07-C060": "近傍処理",
    "F15-C066": "学習重み変更",
    "F10-C028": "損失の頭打ちと停止指標変更",
}
# この表は指標の選択肢だけに適用。原表記・集約方法は書き換えない。
METRICS = {
    "rmspe": "RMSPE",
    "rmsle": "RMSLE",
    "smape": "SMAPE",
    "mrrmse": "MRRMSE",
    "logloss": "logloss（入れ子検証）",
    "LogLoss": "LogLoss（レーダー分類）",
}


def scope(key: str, tag: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, str]:
    roles = {o["role"] for o in rows}
    if roles in ({"背景"}, {"制約"}):
        relation = next(iter(roles))
    elif all(o["form"] in ("reported", "incomparable") for o in rows):
        relation = "記載・診断"
    elif roles <= {"条件", "背景"}:
        relation = "条件"
    else:
        relation = "直接比較"
    method = OPERATIONS.get(key, str(tag["method"]))
    if key == "F12-C080":
        relation = "反例・操作の特定不可"
    if key == "F16-C056":
        relation = "CV直接比較・外部は別run診断"
    if key == "F12-C078":
        relation += "・バッチサイズ変更を伴う"
    return {"method": method, "relation": relation, "label": method + "（" + relation + "）"}

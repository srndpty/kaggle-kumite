"""P2 までの読取専用検証。旧版のゲートを通らない実験入口は使用しない。"""

from protocol import assess_development, development, rescore, source_spec

from kumite.quality_gates import selection_plan_hash

if __name__ == "__main__":
    problems, plan = development()
    source_spec(plan).snapshot()
    assess_development(problems, plan)
    print("開発用の公式サンプル", rescore(problems, problems.sample))
    print("選定計画", selection_plan_hash(plan))

"""Exercise the real export entry with the alternate formal P6 selection."""

from functools import wraps

import export075
from assets import ROOT
from cv import run_map
from plan import stage_plan
from review_gates import audit_holdout

from kumite.contracts import ReconcilerContract


class AlternateReceiptRejected(Exception):
    """Stop the diagnostic before the CLI prints a score."""


def main() -> None:
    calls: list[str] = []
    formal = ReconcilerContract.__call__

    @wraps(formal)
    def observed(self, directory):
        calls.append("reconcile")
        return formal(self, directory)

    @wraps(audit_holdout)
    def alternate(cv, exports, run_id, plan, receipt, assess, contract, reconcilers, score):
        alternate_plan = stage_plan("P6", run_map("P6", ""), p4_recipe="E03")
        alternate_receipt = ROOT / "outputs/selection/p6.json"

        def scored():
            calls.append("score")
            return score()

        from kumite.quality_gates import verify_selection

        verify_selection(cv, alternate_plan, alternate_receipt, assess)
        try:
            audit_holdout(
                cv,
                exports,
                run_id,
                alternate_plan,
                alternate_receipt,
                assess,
                contract,
                reconcilers,
                scored,
            )
        except ValueError as exc:
            if calls or "選定" not in str(exc):
                raise
            print("alternate formal P6 receipt rejected before actual reconcile_holdout and scorer")
            raise AlternateReceiptRejected from exc
        raise RuntimeError("alternate formal receipt was accepted")

    ReconcilerContract.__call__ = observed
    export075.audit_holdout = alternate
    try:
        export075.main()
    except AlternateReceiptRejected:
        return
    finally:
        export075.audit_holdout = audit_holdout
        ReconcilerContract.__call__ = formal


if __name__ == "__main__":
    main()

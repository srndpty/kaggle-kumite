"""#065 Kaggle 方式A 出力シャードのローカル取得・統合・`DerivedAssetStore` 正式登録 CLI。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

from cache import register_shard_cache, verify_registered_shard_cache
from ct_prep import CtPrepSpec
from inputs import DATA_DIR, OUTPUTS_DIR

from kumite.image_prep import ImagePrepSpec

STORE_ROOT = OUTPUTS_DIR / "derived_cache"
DEFAULT_NUM_SHARDS = 16


def _spec_from_args(args: argparse.Namespace) -> CtPrepSpec:
    return CtPrepSpec(
        num_slices=args.num_slices,
        window_center=args.window_center,
        window_width=args.window_width,
        image=ImagePrepSpec(
            size=args.size, mode="square", interpolation="lanczos", jpeg_quality=90, subsampling=2
        ),
    )


def _read_runtime_from_partial(staging_dir: Path, first_manifest: str) -> dict[str, str]:
    raw = cast(
        dict[str, object], json.loads((staging_dir / first_manifest).read_text(encoding="utf-8"))
    )
    meta = cast(dict[str, object], raw["metadata"])
    rt = cast(dict[str, str], meta["runtime_versions"])
    return dict(sorted(rt.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("register", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--num-slices", type=int, default=64)
        p.add_argument("--size", type=int, default=256)
        p.add_argument("--window-center", type=float, default=500.0)
        p.add_argument("--window-width", type=float, default=2000.0)
        p.add_argument("--num-shards", type=int, default=DEFAULT_NUM_SHARDS)
        p.add_argument("--store-root", type=Path, default=STORE_ROOT)
        p.add_argument("--data-dir", type=Path, default=DATA_DIR)
        if name == "register":
            p.add_argument("--staging-dir", type=Path, required=True)
            p.add_argument("--skip-item-decode", action="store_true")
        else:
            p.add_argument("--runtime-json", type=Path, required=True)
            p.add_argument("--verify-item-decode", action="store_true")

    args = parser.parse_args()
    spec = _spec_from_args(args)

    if args.cmd == "register":
        partials = sorted(p.name for p in args.staging_dir.glob("manifest_*.json"))
        if not partials:
            raise FileNotFoundError(f"部分マニフェストがありません: {args.staging_dir}")
        runtime = _read_runtime_from_partial(args.staging_dir, partials[0])
        reg = register_shard_cache(
            staging_dir=args.staging_dir,
            store_root=args.store_root,
            partial_manifest_names=partials,
            num_shards=args.num_shards,
            spec=spec,
            remote_runtime=runtime,
            data_dir=args.data_dir,
            verify_item_decode=not args.skip_item_decode,
        )
        rt_out = args.store_root / f"{reg.cache_id}_runtime.json"
        rt_out.write_text(json.dumps(runtime, indent=2, sort_keys=True), encoding="utf-8")
        print(f"REGISTERED cache_id={reg.cache_id}")
        print(f"  files_dir={reg.files_dir}")
        print(f"  generation={reg.receipt['generation']}")
        print(f"  manifest_sha256={reg.receipt['manifest_sha256']}")
        print(f"  runtime_saved={rt_out}")
    else:
        runtime = cast(dict[str, str], json.loads(args.runtime_json.read_text(encoding="utf-8")))
        ver = verify_registered_shard_cache(
            store_root=args.store_root,
            num_shards=args.num_shards,
            spec=spec,
            remote_runtime=runtime,
            data_dir=args.data_dir,
            verify_item_decode=args.verify_item_decode,
        )
        print(f"VERIFIED cache_id={ver.cache_id} generation={ver.receipt['generation']}")


if __name__ == "__main__":
    main()

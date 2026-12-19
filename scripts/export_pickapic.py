#!/usr/bin/env python3
"""Export Pick-a-Pic v2 train captions to JSONL without downloading image bytes when possible.

Reads only caption and identifier columns from Pick-a-Pic v2 parquet shards
(via PyArrow + HuggingFace Hub or local parquet files) and records exact dataset
revision, split, and subset metadata in a `.meta.json` sidecar.

Usage:
    python scripts/export_pickapic.py \
        --output data/pickapic_train.jsonl \
        --dataset yuvalkirstain/pickapic_v2 \
        --split train \
        --max-rows 50000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def _iter_parquet_captions(
    parquet_paths: List[str],
    max_rows: Optional[int] = None,
    fs: Optional[object] = None,
) -> Iterable[Dict[str, str]]:
    import pyarrow.parquet as pq

    emitted = 0
    for shard_idx, p in enumerate(parquet_paths):
        pf = pq.ParquetFile(p, filesystem=fs) if fs is not None else pq.ParquetFile(p)
        available = set(pf.schema_arrow.names)
        caption_col = "caption" if "caption" in available else ("prompt" if "prompt" in available else None)
        if caption_col is None:
            raise ValueError(f"Parquet file {p} has no caption/prompt column; columns={sorted(available)}")
        id_col = None
        for cand in ("uid", "id", "caption_id", "ranking_id", "best_image_uid"):
            if cand in available:
                id_col = cand
                break
        cols = [caption_col] + ([id_col] if id_col is not None else [])
        row_offset = 0
        for batch in pf.iter_batches(batch_size=4096, columns=cols):
            captions = batch.column(caption_col).to_pylist()
            ids = batch.column(id_col).to_pylist() if id_col is not None else None
            for i, cap in enumerate(captions):
                if cap is None:
                    row_offset += 1
                    continue
                cap_str = str(cap)
                if not cap_str.strip():
                    row_offset += 1
                    continue
                sid = str(ids[i]) if (ids is not None and ids[i] is not None) else f"shard{shard_idx:04d}_row{row_offset}"
                yield {"source_id": sid, "prompt": cap_str}
                emitted += 1
                row_offset += 1
                if max_rows is not None and emitted >= max_rows:
                    return


def export_from_local_parquet(
    parquet_glob_or_dir: Path,
    split: str,
    max_rows: Optional[int],
) -> Tuple[List[Dict[str, str]], Dict[str, object]]:
    if parquet_glob_or_dir.is_dir():
        files = sorted(str(p) for p in parquet_glob_or_dir.rglob("*.parquet") if split in p.name)
        if not files:
            files = sorted(str(p) for p in parquet_glob_or_dir.rglob("*.parquet"))
    else:
        files = [str(parquet_glob_or_dir)]
    if not files:
        raise FileNotFoundError(f"No parquet files found under {parquet_glob_or_dir}")
    rows = list(_iter_parquet_captions(files, max_rows=max_rows))
    meta = {
        "source": "local_parquet",
        "dataset": "pick_a_pic",
        "dataset_revision": "local",
        "split": split,
        "subset": "default",
        "files_read": files,
        "exported_rows": len(rows),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    return rows, meta


def export_from_hf(
    dataset_id: str,
    split: str,
    subset: str,
    revision: Optional[str],
    max_shards: Optional[int],
    max_rows: Optional[int],
) -> Tuple[List[Dict[str, str]], Dict[str, object]]:
    from huggingface_hub import HfApi, HfFileSystem

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    info = api.dataset_info(dataset_id, revision=revision)
    resolved_rev = info.sha

    train_shards = sorted(
        s.rfilename
        for s in info.siblings
        if s.rfilename.endswith(".parquet") and f"{split}" in Path(s.rfilename).name
    )
    if not train_shards:
        raise RuntimeError(
            f"No parquet shards matching split='{split}' found in {dataset_id}@{resolved_rev}."
        )
    if max_shards is not None:
        train_shards = train_shards[:max_shards]

    fs = HfFileSystem(token=token)
    hf_paths = [f"datasets/{dataset_id}@{resolved_rev}/{rel}" for rel in train_shards]
    rows = list(_iter_parquet_captions(hf_paths, max_rows=max_rows, fs=fs))
    meta = {
        "source": "huggingface_parquet_column_projection",
        "dataset": dataset_id,
        "dataset_revision": resolved_rev,
        "split": split,
        "subset": subset,
        "shards_total": len(
            [s for s in info.siblings if s.rfilename.endswith(".parquet") and split in Path(s.rfilename).name]
        ),
        "shards_read": train_shards,
        "exported_rows": len(rows),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    return rows, meta


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export Pick-a-Pic v2 train captions to JSONL.")
    parser.add_argument("--output", type=Path, default=Path("data/pickapic_train.jsonl"))
    parser.add_argument("--dataset", type=str, default="yuvalkirstain/pickapic_v2")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--subset", type=str, default="default")
    parser.add_argument("--revision", type=str, default=None, help="Optional HF dataset revision SHA/tag.")
    parser.add_argument("--local-parquet", type=Path, default=None, help="Read from local parquet file/dir instead of HF.")
    parser.add_argument("--max-shards", type=int, default=1, help="Number of train parquet shards to read (0 = all).")
    parser.add_argument("--max-rows", type=int, default=50000, help="Maximum caption rows to export (0 = all).")
    args = parser.parse_args(argv)

    max_rows = args.max_rows if args.max_rows and args.max_rows > 0 else None
    max_shards = args.max_shards if args.max_shards and args.max_shards > 0 else None

    if args.local_parquet is not None:
        rows, meta = export_from_local_parquet(args.local_parquet, args.split, max_rows)
    else:
        rows, meta = export_from_hf(
            dataset_id=args.dataset,
            split=args.split,
            subset=args.subset,
            revision=args.revision,
            max_shards=max_shards,
            max_rows=max_rows,
        )

    if len(rows) < 20:
        raise RuntimeError(
            f"Exported only {len(rows)} rows (< 20). Refusing to write incomplete dataset."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.output.with_suffix(args.output.suffix + ".tmp")
    with tmp_out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_out, args.output)

    meta_path = args.output.with_suffix(".meta.json")
    tmp_meta = meta_path.with_suffix(".meta.json.tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)

    print(f"Exported {len(rows)} rows to {args.output} (metadata: {meta_path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

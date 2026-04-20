#!/usr/bin/env python
# ingest.py — CLI entry point for document ingestion
# Usage:
#   python ingest.py          — Ingest only new/changed files
#   python ingest.py --force  — Rebuild entire index
#   python ingest.py --status — Show index status

import argparse
import sys

from src.rag.ingest import run_ingest, get_ingest_status


def main():
    parser = argparse.ArgumentParser(description="Ingest tai lieu vao he thong RAG")
    parser.add_argument("--force", action="store_true", help="Xoa va build lai toan bo index")
    parser.add_argument("--status", action="store_true", help="Hien thi trang thai index")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size cho embedding")
    args = parser.parse_args()

    if args.status:
        status = get_ingest_status()
        print(f"\n{'='*40}")
        print(f"  Index san sang: {'Co' if status['index_ready'] else 'Chua'}")
        print(f"  File trong data/: {status['total_files_in_data']}")
        print(f"  File da index: {status['total_indexed_files']}")
        if status['has_unindexed']:
            print(f"  File chua index: {', '.join(status['unindexed_files'])}")
        print(f"{'='*40}\n")
        return

    success = run_ingest(
        force_rebuild=args.force,
        embed_batch_size=args.batch_size,
    )

    if not success:
        print("\n[!] Ingest THAT BAI. Kiem tra log o tren.", flush=True)
        sys.exit(1)
    else:
        print("\n[OK] Da hoan tat!", flush=True)


if __name__ == "__main__":
    main()

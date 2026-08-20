"""Migrate old result JSONs (raw result dict) to new {"args", "result"} format.

Usage:
    python migrate_results.py [results_dir]
"""
import json
import sys
from pathlib import Path


def migrate(path: Path) -> bool:
    with path.open() as f:
        data = json.load(f)

    if isinstance(data, dict) and set(data.keys()) >= {"args", "result"}:
        return False

    payload = {"args": None, "result": data}
    with path.open("w") as f:
        json.dump(payload, f, indent=2, default=str)
    return True


def main() -> None:
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    if not results_dir.is_dir():
        print(f"not a directory: {results_dir}", file=sys.stderr)
        sys.exit(1)

    migrated = skipped = 0
    for path in sorted(results_dir.glob("*.json")):
        try:
            if migrate(path):
                print(f"[migrated] {path}")
                migrated += 1
            else:
                print(f"[skip]     {path} (already new format)")
                skipped += 1
        except json.JSONDecodeError as e:
            print(f"[error]    {path}: {e}", file=sys.stderr)

    print(f"done: {migrated} migrated, {skipped} skipped")


if __name__ == "__main__":
    main()

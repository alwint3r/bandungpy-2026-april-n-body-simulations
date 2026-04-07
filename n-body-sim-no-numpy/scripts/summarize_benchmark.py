from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    result_path = root / "output" / "latest_benchmark.json"
    if not result_path.exists():
        print(
            "No live benchmark JSON found; use sample results or run the benchmark first."
        )
        return

    results = json.loads(result_path.read_text(encoding="utf-8"))
    print("Benchmark summary")
    print("=================")
    loaded_from = results.get("loaded_from", {})
    if loaded_from:
        print("Loaded artifacts")
        print("-------------------")
        for label in ["pure", "nuitka", "cython"]:
            path = loaded_from.get(label)
            if path:
                print(f"{label}: {path}")
        print()

    for row in results["rows"]:
        pure = row["pure"]
        nuitka = row["nuitka"]
        cython = row["cython"]
        nuitka_ratio = pure / nuitka if nuitka else None
        cython_ratio = pure / cython if cython else None
        nuitka_label = (
            f"{nuitka_ratio:.2f}x of pure speed"
            if nuitka_ratio is not None
            else "unavailable"
        )
        cython_label = (
            f"{cython_ratio:.2f}x of pure speed"
            if cython_ratio is not None
            else "unavailable"
        )
        print(f"{row['bodies']} bodies: Nuitka {nuitka_label}, Cython {cython_label}")


if __name__ == "__main__":
    main()

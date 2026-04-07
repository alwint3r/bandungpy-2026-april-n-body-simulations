from __future__ import annotations

from pathlib import Path


def line_count(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    pure_path = root / "src" / "nbody_no_numpy" / "sim_pure.py"
    nuitka_path = root / "src" / "nbody_no_numpy" / "sim_nuitka.py"
    cython_path = root / "src" / "nbody_no_numpy" / "sim_cython.pyx"

    pure_text = pure_path.read_text(encoding="utf-8")
    nuitka_text = nuitka_path.read_text(encoding="utf-8")

    print("Source comparison")
    print("=================")
    print(f"Pure Python lines : {line_count(pure_path)}")
    print(f"Nuitka lines      : {line_count(nuitka_path)}")
    print(f"Cython lines      : {line_count(cython_path)}")
    print(f"Nuitka identical  : {'yes' if pure_text == nuitka_text else 'no'}")


if __name__ == "__main__":
    main()

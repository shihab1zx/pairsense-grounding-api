"""Refresh the bonus ZIP from this workspace while excluding large weights."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
archive = root.parent.parent / "PairSense_Bonus_Live_Demo.zip"
temporary = archive.with_suffix(".updated.zip")
skip_dirs = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "tmp"}
skip_prefixes = ("models/ens_plus_rl/", "models/deberta_cons_l1.0/")

with ZipFile(archive, "r") as old, ZipFile(temporary, "w", ZIP_DEFLATED) as new:
    current = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if any(part in skip_dirs for part in path.relative_to(root).parts):
            continue
        if relative.startswith(skip_prefixes) or path.suffix.lower() == ".zip":
            continue
        current[relative] = path
    for entry in old.infolist():
        relative = entry.filename.removeprefix("pairsense/")
        if relative not in current:
            new.writestr(entry, old.read(entry.filename))
    for relative, path in current.items():
        new.write(path, f"pairsense/{relative}")

temporary.replace(archive)
print(f"Updated {archive} ({archive.stat().st_size / 1024**2:.1f} MiB)")

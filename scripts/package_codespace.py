"""Create the small application archive for the Codespaces upload."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
out = root / "tmp" / "pairsense-ensemble.zip"
out.parent.mkdir(exist_ok=True)
files = [root / name for name in ("pyproject.toml", "README.md", "Dockerfile.ensemble", ".dockerignore", "deploy/codespaces/deploy_ensemble.sh")]
files.extend(p for p in (root / "src").rglob("*") if p.is_file() and p.suffix in {".py", ".html"})
with ZipFile(out, "w", ZIP_DEFLATED) as archive:
    for path in files:
        archive.write(path, path.relative_to(root).as_posix())
print(out)

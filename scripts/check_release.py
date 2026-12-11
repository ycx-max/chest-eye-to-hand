"""Check the public tree before publishing; never read machine credentials."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PNG = {f"docs/screenshots/{name}.png" for name in
       ("01-mount", "02-training", "03-validation", "04-results")}
PNG |= {f"src/autocalib/resources/demo/{name}.png" for name in
        ("mount", "training", "validation", "complete")}
MEDIA = {"docs/media/calibration-sampling-preview.gif", "docs/media/calibration-sampling-preview.mp4"}
ALLOWED_ROOT = {"src", "tests", "config", "docs", "scripts", ".github"}
ALLOWED_FILES = {"README.md", "THIRD_PARTY_NOTICES.md", "LICENSE",
                 ".gitignore", "MANIFEST.in", "pyproject.toml", "run.sh"}
# Assemble sensitive markers so the scanner's source does not trigger itself.
PATTERNS = [r"r"+"dp_[A-Za-z0-9_-]{12,}", r"devops"+"\\.lingrobotics\\.com",
            r"/home/"+"nvidia/workspace", r"/srv/"+"codex",
            r"kitt15-"+"[0-9]{3}", r"192\\.168\\.[0-9]+\\.[0-9]+",
            r"-----BEGIN "+"[A-Z ]*PRIVATE KEY-----",
            r"github_"+"pat_[A-Za-z0-9_]+", r"gh"+"[pousr]_[A-Za-z0-9]{20,}"]
FORBIDDEN_PARTS = {"sessions", "results", "logs", "diagnostics", ".deps",
                   ".venv", "__pycache__", "node_modules", ".ssh"}
FORBIDDEN_EXT = {".urdf", ".stl", ".dae", ".bag", ".db3", ".mcap", ".pyc", ".pem"}

def main():
    raw = subprocess.check_output(
        ["git", "ls-files", "-c", "-o", "--exclude-standard", "-z"], cwd=ROOT)
    errors, checked = [], 0
    for name in sorted(set(raw.decode().split("\0")) - {""}):
        path = ROOT / name
        if not path.exists():
            continue  # deletions are expected when replacing the old project
        if path.is_symlink():
            errors.append(name + ": symlink is not a public source artifact")
            continue
        rel = Path(name)
        if name not in ALLOWED_FILES and rel.parts[0] not in ALLOWED_ROOT:
            errors.append(name + ": outside release allowlist")
        if FORBIDDEN_PARTS.intersection(rel.parts) or path.suffix.lower() in FORBIDDEN_EXT:
            errors.append(name + ": runtime or vendor artifact")
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4"}:
            if name not in PNG | MEDIA:
                errors.append(name + ": unreviewed image")
        else:
            try:
                text = path.read_text(encoding="utf-8")
                for pattern in PATTERNS:
                    if re.search(pattern, text):
                        errors.append(name + ": private site/credential marker")
            except UnicodeDecodeError:
                errors.append(name + ": unexpected binary")
        checked += 1
    for name in PNG | MEDIA:
        if not (ROOT / name).is_file():
            errors.append(name + ": missing preview asset")
    for original in (ROOT / "config").rglob("*.yaml"):
        packed = ROOT / "src/autocalib/resources" / original.relative_to(ROOT)
        if not packed.exists() or original.read_bytes() != packed.read_bytes():
            errors.append(str(original.relative_to(ROOT)) + ": packaged template differs")
    demo = ROOT / "src/autocalib/resources/demo"
    metadata = json.loads((demo / "recording.json").read_text())
    for name, entry in metadata["images"].items():
        if hashlib.sha256((demo / (name + ".png")).read_bytes()).hexdigest() != entry["image_sha256"]:
            errors.append(name + ": recorded image hash mismatch")
    if not metadata["result"].get("preview_only"):
        errors.append("recorded metrics must declare preview_only")
    if any(key.startswith("T_") for key in metadata["result"]):
        errors.append("recorded metrics must omit deployment extrinsics")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Public release check passed: {checked} files, {len(PNG | MEDIA)} approved media files.")

if __name__ == "__main__":
    main()

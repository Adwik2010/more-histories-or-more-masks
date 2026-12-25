import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MANIFEST = json.loads((ROOT / "experiments" / "manifest.json").read_text(encoding="utf-8"))

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def extract(path):
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            dest = (ROOT / name).resolve()
            if not dest.is_relative_to(ROOT) or name.split("/")[0] not in {"prior", "docs", "data", "results"}:
                raise ValueError(name)
            raw = archive.read(name)
            if dest.exists():
                if dest.read_bytes() != raw:
                    raise FileExistsError(f"Local changes in {name}. Use a clean copy to unpack.")
                continue
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(raw)

def prepare():
    for name, sha in MANIFEST["files"].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Checksum mismatch for {name}")
    with tempfile.TemporaryDirectory(dir=ROOT) as work:
        for name, spec in MANIFEST["bundles"].items():
            parts = [DATA / item for item in spec["parts"]]
            path = parts[0] if len(parts) == 1 else Path(work) / name
            if len(parts) > 1:
                with path.open("wb") as stream:
                    for part in parts:
                        with part.open("rb") as source:
                            shutil.copyfileobj(source, stream)
            if digest(path) != spec["sha256"]:
                raise ValueError(f"Checksum mismatch for {name}")
            if name == "masked-losses.zip":
                dest = ROOT / "replay" / name
                dest.parent.mkdir(exist_ok=True)
                if dest.exists():
                    if digest(dest) != spec["sha256"]:
                        raise FileExistsError(dest)
                else:
                    shutil.copyfile(path, dest)
            else:
                extract(path)
            print("Verified", name)
    print("Ready")

if __name__ == "__main__":
    prepare()


"""Download and check the FashionIQ artifacts used by the RunPod service."""
import argparse
import hashlib
import json
import shutil
import os
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile


def nonempty(path):
    return path.is_file() and path.stat().st_size > 0


def prepare_dataset(root, slug, required, check_only):
    name = slug.rsplit("/", 1)[1]
    destination = root / name
    missing = [filename for filename in required if not nonempty(destination / filename)]
    if not missing:
        print(f"OK {destination}", flush=True)
        return
    if check_only:
        raise ValueError(f"{destination}: missing or empty files: {', '.join(missing[:8])}")

    from kagglehub import dataset_download

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{name}-", dir=root) as temporary:
        staging = Path(dataset_download(slug, output_dir=str(Path(temporary) / "dataset")))
        # Some Kaggle archives contain an extra subdirectory. The service reads files by basename.
        files = {}
        for path in staging.rglob("*"):
            if nonempty(path):
                files.setdefault(path.name, []).append(path)
        wanted = set(required)
        if name == "fashion-iq-images":
            wanted.update(filename for filename in files if Path(filename).suffix.lower() in {".png", ".jpg", ".jpeg"})
        elif name.startswith("mcot-vectors"):
            wanted.update(filename for filename in files if Path(filename).suffix in {".pt", ".json"})
        for filename in sorted(wanted):
            if len(files.get(filename, ())) != 1:
                raise ValueError(f"{slug}: expected one nonempty {filename}, found {len(files.get(filename, ()))}")
        ready = Path(temporary) / "ready"
        ready.mkdir()
        for filename in sorted(wanted):
            files[filename][0].replace(ready / filename)
        if not destination.exists():
            ready.rename(destination)
        else:
            for source in ready.iterdir():
                target = destination / source.name
                if not nonempty(target):
                    source.replace(target)
    print(f"OK {destination}", flush=True)


def prepare_gallery(args):
    """Convert Kaggle NumPy IDs in the vLLM environment before backend startup."""
    import numpy as np
    import torch

    allowed = [np.ndarray, np.dtype, np._core.multiarray._reconstruct, np.dtypes.StrDType]
    with torch.serialization.safe_globals(allowed):
        original = torch.load(args.source, map_location="cpu", weights_only=True)
    ids = original["ids"].tolist() if isinstance(original["ids"], np.ndarray) else original["ids"]
    features = original["features"]
    if (not isinstance(ids, list) or not all(isinstance(asin, str) and asin for asin in ids)
            or len(ids) < 5 or len(set(ids)) != len(ids)
            or not isinstance(features, torch.Tensor) or features.shape != (len(ids), 1024)
            or not torch.isfinite(features).all()):
        raise ValueError("Invalid Toptee gallery IDs or vectors.")
    with args.source.open("rb") as stream:
        # hash_file is not available in the project's Python 3.10 environment.
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    with NamedTemporaryFile(dir=args.destination.parent, suffix=".part", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save({"ids": ids, "features": features, "source_sha256": digest.hexdigest()}, temporary)
        temporary.replace(args.destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Prepared {len(ids)} Kaggle Toptee vectors. Source SHA-256 {digest.hexdigest()}.")


def extract_regions(args):
    """Extract validation features from a local release ZIP without loading PyTorch."""
    annotations = Path(__file__).resolve().parents[1] / "data/fiq/llm_data"
    dest = Path(os.environ.get("MCOT_DATA_DIR", Path.home() / "mcot-data")) / "seg_features_vit-h_patch"
    wanted = {q["candidate"] for category in args.categories
              for q in json.loads((annotations / f"cap_llm.{category}.val.json").read_text(encoding="utf-8"))}
    with ZipFile(args.archive) as archive:
        members = {}
        for member in archive.infolist():
            name = PurePosixPath(member.filename.replace("\\", "/"))
            image_id = name.parent.name
            if image_id not in wanted or name.name != "seg_feature.pt":
                continue
            if image_id in members or not member.file_size:
                raise ValueError(f"Duplicate or empty region feature for {image_id}")
            members[image_id] = member
        missing = wanted - members.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} region features, e.g. {sorted(missing)[:5]}")
        for image_id, member in members.items():
            path = dest / image_id / "seg_feature.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                try:
                    with archive.open(member) as src:
                        shutil.copyfileobj(src, tmp)
                    tmp.close()
                    Path(tmp.name).replace(path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
    print(f"{len(members)} features in {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check local files without downloading.")
    parser.add_argument("--images-only", action="store_true", help="Prepare only the FashionIQ image dataset.")
    commands = parser.add_subparsers(dest="command")
    gallery = commands.add_parser("gallery", help="Convert Toptee gallery IDs.")
    gallery.add_argument("source", type=Path)
    gallery.add_argument("destination", type=Path)
    regions = commands.add_parser("regions", help="Extract precomputed validation features.")
    regions.add_argument("archive", type=Path)
    regions.add_argument("categories", nargs="+", choices=("dress", "shirt", "toptee"))
    args = parser.parse_args()
    if args.command:
        if args.check or args.images_only:
            parser.error("--check and --images-only apply only to Kaggle datasets.")
        if args.command == "gallery":
            return prepare_gallery(args)
        return extract_regions(args)

    root = Path(os.environ.get("MCOT_DATA_DIR", Path.home() / "mcot-data")).expanduser()
    manifest = Path(__file__).resolve().parents[1] / "configs/fashioniq_qwen_queries.json"
    queries = json.loads(manifest.read_text(encoding="utf-8"))["queries"]
    images = sorted({f"{query[field]}.png" for query in queries for field in ("candidate", "target")})
    image_dataset = ("thichuy/fashion-iq-images", images)
    datasets = [image_dataset] if args.images_only else [
        ("thichuy/mcot-mvs-weights-full", ("dress.pt", "shirt.pt", "toptee.pt",
                                        "ram_plus_swin_large_14m.pth", "sam2.1_hiera_large.pt")),
        ("thichuy/mcot-vectors", ("gallery_dress_vectors.pt",)),
        ("b22dckh099lngminhqu/mcot-vectors-toptee", ("gallery_toptee_vectors.pt",)),
        image_dataset,
    ]
    for slug, required in datasets:
        try:
            prepare_dataset(root, slug, required, args.check)
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            parser.exit(1, f"Data setup failed for {slug}: {error}\n")


if __name__ == "__main__":
    main()

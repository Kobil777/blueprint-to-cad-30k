#!/usr/bin/env python3
"""Cross-platform self-verification & streaming WebDataset loader for Blueprint-to-CAD 30K (Python 3.8+)."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

JSONL_FILES = (
    "manifest.jsonl",
    "specs_verified.jsonl",
    "text_to_cad_prompts.jsonl",
    "vlm_sft_chatml.jsonl",
    "specs_dpo_factcheck.jsonl",
)

REQUIRED_CAD_REL_FILES = frozenset({
    "model.step",
    "model.stl",
    "meta.json",
    "brep_graph.json",
    "pointcloud_4096.npz",
    "blueprint/sheet_4views.png",
    "blueprint/sheet_4views.svg",
    "blueprint/vectors_2d.json",
})


def normalize_path(name: str) -> str:
    clean = name.replace("\\", "/").lstrip("/")
    while clean.startswith("./"):
        clean = clean[2:]
    return clean


def match_member_id(member_name: str, known_ids: set[str]) -> str | None:
    clean = normalize_path(member_name)
    parts = clean.split("/")
    if len(parts) > 1:
        for seg in reversed(parts[:-1]):
            if seg in known_ids:
                return seg
    fname = parts[-1]
    stem_last = fname.rsplit(".", 1)[0]
    if stem_last in known_ids:
        return stem_last
    for pos in reversed([i for i, ch in enumerate(stem_last) if ch in "_-."]):
        cand = stem_last[:pos]
        if cand in known_ids:
            return cand
    return None


def load_index(root: Path) -> list[dict]:
    idx_path = root / "index.jsonl"
    if not idx_path.is_file():
        raise FileNotFoundError(f"index.jsonl not found in {root}")
    return [json.loads(ln) for ln in idx_path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]


def iter_paired_samples(
    root: Path,
    split: str | None = None,
    decode_images: bool = True,
    load_cad: bool = True,
) -> Iterator[dict]:
    """
    Zero-extraction paired streamer for PyTorch / VLM / 3D pipelines.
    Yields dicts with: part_id, source_generator, material_preset, watertight, split, poses, views, cad_files.
    """
    Image = None
    if decode_images:
        try:
            from PIL import Image as _Image
            Image = _Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required when decode_images=True: pip install pillow") from exc

    rows = load_index(root)
    known_ids = {r["part_id"] for r in rows}
    if split is not None:
        rows = [r for r in rows if r["split"] == split]

    grouped: dict[tuple[str, str | None], list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["render_shard"], r.get("cad_shard"))].append(r)

    for (r_name, c_name), shard_rows in sorted(grouped.items()):
        r_path = root / r_name
        if not r_path.is_file():
            raise FileNotFoundError(f"Render shard not found: {r_path}")

        c_path = None
        if load_cad and c_name:
            c_path = root / c_name
            if not c_path.is_file():
                raise FileNotFoundError(f"Paired CAD shard not found: {c_path}")

        with tarfile.open(r_path, "r") as r_tar:
            r_map: dict[str, list[tarfile.TarInfo]] = defaultdict(list)
            for m in r_tar.getmembers():
                if not m.isfile():
                    continue
                pid = match_member_id(m.name, known_ids)
                if pid is not None:
                    r_map[pid].append(m)

            c_tar = tarfile.open(c_path, "r") if c_path is not None else None
            try:
                c_map: dict[str, list[tarfile.TarInfo]] = defaultdict(list)
                if c_tar is not None:
                    for m in c_tar.getmembers():
                        if not m.isfile():
                            continue
                        pid = match_member_id(m.name, known_ids)
                        if pid is not None:
                            c_map[pid].append(m)

                for r in shard_rows:
                    pid = r["part_id"]
                    views: dict[str, object] = {}
                    poses = None
                    for m in sorted(r_map.get(pid, []), key=lambda x: x.name):
                        fh = r_tar.extractfile(m)
                        if fh is None:
                            continue
                        with fh:
                            raw = fh.read()
                        norm = normalize_path(m.name)
                        if norm.endswith(".webp"):
                            if decode_images and Image is not None:
                                im = Image.open(io.BytesIO(raw))
                                im.load()
                                views[norm] = im
                            else:
                                views[norm] = raw
                        elif norm.endswith("camera_poses.json"):
                            poses = json.loads(raw.decode("utf-8"))

                    cad_files: dict[str, bytes] = {}
                    if c_tar is not None:
                        for m in sorted(c_map.get(pid, []), key=lambda x: x.name):
                            fh = c_tar.extractfile(m)
                            if fh is None:
                                continue
                            with fh:
                                cad_files[normalize_path(m.name)] = fh.read()

                    yield {
                        "part_id": pid,
                        "source_generator": r["source_generator"],
                        "material_preset": r["material_preset"],
                        "watertight": r["watertight"],
                        "split": r["split"],
                        "poses": poses,
                        "views": views,
                        "cad_files": cad_files,
                    }
            finally:
                if c_tar is not None:
                    c_tar.close()


def parse_sha256sums(root: Path) -> list[tuple[str, str]]:
    sha_file = root / "SHA256SUMS.txt"
    if not sha_file.is_file():
        raise FileNotFoundError(f"SHA256SUMS.txt not found in {root}")
    entries: list[tuple[str, str]] = []
    seen_names: set[str] = set()
    for ln in sha_file.read_text(encoding="utf-8-sig").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        expected, fname = ln.split(None, 1)
        fname = fname.lstrip("*").strip()
        if len(expected) != 64 or any(c not in "0123456789abcdefABCDEF" for c in expected):
            raise ValueError(f"Invalid SHA-256 hex digest in SHA256SUMS.txt: {expected}")
        if fname in seen_names:
            raise ValueError(f"Duplicate filename in SHA256SUMS.txt: {fname}")
        seen_names.add(fname)
        entries.append((expected.lower(), fname))
    return entries


def verify_sha256sums(root: Path) -> None:
    entries = parse_sha256sums(root)
    for idx, (expected, fname) in enumerate(entries, 1):
        fpath = root / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing file listed in SHA256SUMS.txt: {fname}")
        h = hashlib.sha256()
        with fpath.open("rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        actual = h.hexdigest().lower()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {fname}: expected {expected}, got {actual}")
        print(f"  [SHA OK {idx}/{len(entries)}] {fname}")
    print(f"[PASS] All {len(entries)} files verified against SHA256SUMS.txt")


def inspect_tier(root: Path, max_samples: int = 5) -> None:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to inspect WebP renders: pip install pillow (or use --sha-only)") from exc

    rows = load_index(root)
    known_ids = {r["part_id"] for r in rows}
    row_by_id = {r["part_id"]: r for r in rows}
    assert len(known_ids) == len(rows), "Duplicate part_id detected in index.jsonl"

    idx_gen_dist = dict(sorted(Counter(r["source_generator"] for r in rows).items()))
    idx_mat_dist = dict(sorted(Counter(r["material_preset"] for r in rows).items()))
    idx_split_dist = dict(sorted(Counter(r["split"] for r in rows).items()))

    sha_listed = {fname for _, fname in parse_sha256sums(root)}
    for fname in sha_listed:
        if not (root / fname).is_file():
            raise FileNotFoundError(f"File listed in SHA256SUMS.txt is missing: {fname}")

    for p in root.iterdir():
        if p.is_file() and p.suffix in {".tar", ".jsonl"}:
            assert p.name in sha_listed, f"Unlisted archive/jsonl outside SHA256SUMS.txt: {p.name}"

    manifest_path = root / "MANIFEST.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        assert manifest["parts_count"] == len(rows), "MANIFEST.json parts_count mismatch"
        assert manifest.get("generators_distribution") == idx_gen_dist, "MANIFEST.json generators_distribution mismatch"
        assert manifest.get("materials_distribution") == idx_mat_dist, "MANIFEST.json materials_distribution mismatch"
        assert manifest.get("splits_counts") == idx_split_dist, "MANIFEST.json splits_counts mismatch"
        for entry in manifest.get("archives", []) + manifest.get("annotations", []):
            fp = root / entry["filename"]
            if not fp.is_file():
                raise FileNotFoundError(f"Missing release file from MANIFEST.json: {entry['filename']}")
            if fp.stat().st_size != entry["size_bytes"]:
                raise ValueError(
                    f"Size mismatch for {entry['filename']}: expected {entry['size_bytes']} bytes, got {fp.stat().st_size}"
                )
            assert entry["filename"] in sha_listed, f"{entry['filename']} missing from SHA256SUMS.txt"
        for core_meta in ("index.jsonl", "splits.json", "MANIFEST.json", "quick_loader.py"):
            if (root / core_meta).is_file():
                assert core_meta in sha_listed, f"{core_meta} missing from SHA256SUMS.txt"

    splits_path = root / "splits.json"
    if splits_path.is_file():
        sp_data = json.loads(splits_path.read_text(encoding="utf-8-sig"))
        assert sp_data["counts"] == idx_split_dist, "splits.json counts mismatch"
        sp_seen: set[str] = set()
        for sp_name, pids in sp_data["splits"].items():
            for pid in pids:
                assert pid not in sp_seen, f"Duplicate part_id in splits.json: {pid}"
                assert row_by_id[pid]["split"] == sp_name, f"Split mismatch for {pid}"
                sp_seen.add(pid)
        assert sp_seen == known_ids, "splits.json IDs do not match index.jsonl"

    jsonl_checked = []
    for jf in JSONL_FILES:
        jp = root / jf
        if not jp.is_file():
            continue
        cnt = 0
        with jp.open("r", encoding="utf-8-sig") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                obj = json.loads(ln)
                pid = obj["part_id"]
                assert pid in known_ids, f"Out-of-tier part_id {pid} in {jf}"
                if "split" in obj:
                    assert obj["split"] == row_by_id[pid]["split"], f"Split mismatch in {jf} for {pid}"
                cnt += 1
        jsonl_checked.append(f"{jf}={cnt}")

    print(f"Index loaded: {len(rows)} parts | {len(idx_gen_dist)} generators | splits={idx_split_dist}")
    if jsonl_checked:
        print(f"JSONL verified (0 leakage): {', '.join(jsonl_checked)}")

    for sp_name in sorted(idx_split_dist.keys()):
        dec = (sp_name == "train")
        with contextlib.closing(iter_paired_samples(root, split=sp_name, decode_images=dec, load_cad=True)) as it:
            stream_sample = next(it)
        assert len(stream_sample["views"]) == 6 and isinstance(stream_sample["poses"], dict), f"iter_paired_samples failed on {sp_name}"
        s_pid = stream_sample["part_id"]
        s_cad_rels = {k[len(s_pid) + 1:] if k.startswith(s_pid + "/") else k for k in stream_sample["cad_files"]}
        assert REQUIRED_CAD_REL_FILES.issubset(s_cad_rels), f"iter_paired_samples CAD check failed on {sp_name}"

    first_shard = rows[0]["render_shard"]
    first_shard_rows = [r for r in rows if r["render_shard"] == first_shard]
    chosen: list[dict] = []
    seen_cats: set[str] = set()
    for r in first_shard_rows:
        if r["source_generator"] not in seen_cats:
            chosen.append(r)
            seen_cats.add(r["source_generator"])
            if len(chosen) >= max_samples:
                break
    if not chosen:
        chosen = rows[:1]
    chosen_ids = {r["part_id"] for r in chosen}

    r_tar = root / first_shard
    found_views: dict[str, int] = {pid: 0 for pid in chosen_ids}
    found_meta: dict[str, bool] = {pid: False for pid in chosen_ids}
    with tarfile.open(r_tar, "r") as tar:
        for m in tar:
            if not m.isfile():
                continue
            pid = match_member_id(m.name, known_ids)
            if pid not in chosen_ids:
                continue
            fh = tar.extractfile(m)
            if fh is None:
                continue
            with fh:
                raw = fh.read()
            if m.name.endswith(".webp"):
                im = Image.open(io.BytesIO(raw))
                assert im.mode == "RGBA" and im.size == (1024, 1024), f"Unexpected image {m.name}: {im.mode} {im.size}"
                found_views[pid] += 1
            elif m.name.endswith("camera_poses.json"):
                meta = json.loads(raw.decode("utf-8"))
                assert isinstance(meta, dict) and len(meta) > 0, f"Empty/invalid camera_poses.json for {pid}"
                found_meta[pid] = True

    for pid in chosen_ids:
        assert found_views[pid] == 6 and found_meta[pid], (
            f"Incomplete render for {pid}: views={found_views[pid]}, meta={found_meta[pid]}"
        )

    cad_by_shard: dict[str, set[str]] = {}
    for r in chosen:
        cs = r.get("cad_shard")
        if cs:
            cad_by_shard.setdefault(cs, set()).add(r["part_id"])

    cad_note = ""
    if cad_by_shard:
        cad_rels: dict[str, set[str]] = {pid: set() for pid in chosen_ids}
        for cs_name, expected_pids in cad_by_shard.items():
            c_tar = root / cs_name
            if not c_tar.is_file():
                raise FileNotFoundError(f"Paired CAD shard not found: {c_tar}")
            with tarfile.open(c_tar, "r") as tar:
                for m in tar:
                    if not m.isfile():
                        continue
                    norm = normalize_path(m.name)
                    pid = match_member_id(norm, known_ids)
                    if pid in expected_pids:
                        prefix = pid + "/"
                        rel = norm[len(prefix):] if norm.startswith(prefix) else norm
                        cad_rels[pid].add(rel)
        for pid in chosen_ids:
            assert REQUIRED_CAD_REL_FILES.issubset(cad_rels[pid]), (
                f"Missing required CAD files for {pid}: {sorted(REQUIRED_CAD_REL_FILES - cad_rels[pid])}"
            )
        min_c = min(len(v) for v in cad_rels.values())
        max_c = max(len(v) for v in cad_rels.values())
        c_str = f"{min_c}" if min_c == max_c else f"{min_c}-{max_c}"
        cad_note = f" | paired CAD OK ({', '.join(sorted(cad_by_shard))}, {c_str} files/part)"

    print(
        f"[PASS] Verified SHA256SUMS coverage, MANIFEST stats & sizes, iter_paired_samples({sorted(idx_split_dist)}), "
        f"and {len(chosen)} diverse samples in {first_shard}: 6/6 RGBA 1024x1024 WebP + camera_poses.json OK{cad_note}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Verify and inspect a Blueprint-to-CAD 30K release tier")
    ap.add_argument("path", nargs="?", default=".", help="Path to tier folder (default: current directory)")
    ap.add_argument("--verify-sha", action="store_true", help="Verify SHA-256 checksums for all files and inspect samples")
    ap.add_argument("--sha-only", action="store_true", help="Verify SHA-256 checksums only (no Pillow required)")
    ap.add_argument("--samples", type=int, default=5, help="Number of diverse sample parts to decode and check (default: 5)")
    args = ap.parse_args()
    root_dir = Path(args.path)
    if args.verify_sha or args.sha_only:
        verify_sha256sums(root_dir)
    if not args.sha_only:
        inspect_tier(root_dir, max_samples=max(1, args.samples))

from __future__ import annotations

import csv
import hashlib
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "research" / "financial_reports"
DEST = ROOT / "data" / "raw" / "financial_report"
OLD_PREFIX = "data/research/financial_reports/"
NEW_PREFIX = "data/raw/financial_report/"
CSV_FILES = [
    ROOT / "outputs" / "quality" / "financial_report_metadata.csv",
    ROOT / "outputs" / "quality" / "financial_report_download_log.csv",
    ROOT / "outputs" / "quality" / "financial_report_candidates.csv",
]
CONFIG = ROOT / "config" / "financial_report_sources.yaml"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unique_destination(path: Path) -> Path:
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    counter = 1
    while True:
        candidate = path.with_name(f"{stem}_moved_{counter}{suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def update_csv_paths(path: Path, moved_paths: dict[str, str]) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return 0
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
    if "file_path" not in fieldnames:
        return 0

    changed = 0
    for row in rows:
        value = (row.get("file_path") or "").replace("\\", "/")
        if value.startswith(OLD_PREFIX):
            old_relative = value[len(OLD_PREFIX):]
            row["file_path"] = moved_paths.get(old_relative, NEW_PREFIX + old_relative)
            changed += 1

    if changed:
        backup = path.with_suffix(path.suffix + ".before_move.bak")
        if not backup.exists():
            shutil.copy2(path, backup)
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)
    return changed


def update_config() -> bool:
    if not CONFIG.exists():
        print(f"[WARN] Không thấy config: {CONFIG}")
        return False
    original = CONFIG.read_text(encoding="utf-8")
    updated, n = re.subn(
        r"(?m)^(\s*download_root:\s*).+$",
        r"\1data/raw/financial_report",
        original,
        count=1,
    )
    if n and updated != original:
        backup = CONFIG.with_suffix(CONFIG.suffix + ".before_move.bak")
        if not backup.exists():
            shutil.copy2(CONFIG, backup)
        CONFIG.write_text(updated, encoding="utf-8")
        print("[OK] Đã cập nhật download_root trong config.")
        return True
    if "download_root: data/raw/financial_report" in original:
        print("[OK] Config đã trỏ đúng data/raw/financial_report.")
        return True
    print("[WARN] Không tự nhận diện được dòng download_root; hãy kiểm tra config thủ công.")
    return False


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    moved = 0
    duplicates = 0
    moved_paths: dict[str, str] = {}

    if SOURCE.exists():
        files = [p for p in SOURCE.rglob("*") if p.is_file()]
        for source_file in files:
            relative = source_file.relative_to(SOURCE)
            target = DEST / relative
            target.parent.mkdir(parents=True, exist_ok=True)

            if target.exists() and sha256(target) == sha256(source_file):
                source_file.unlink()
                duplicates += 1
            else:
                if target.exists():
                    target = unique_destination(target)
                shutil.move(str(source_file), str(target))
                moved += 1
            moved_paths[relative.as_posix()] = target.relative_to(ROOT).as_posix()

        # Remove empty source folders only; files and non-empty folders are retained.
        for folder in sorted((p for p in SOURCE.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            try:
                folder.rmdir()
            except OSError:
                pass
        try:
            SOURCE.rmdir()
        except OSError:
            pass
    else:
        print("[INFO] Không tìm thấy thư mục nguồn data/research/financial_reports.")

    csv_updates = 0
    for csv_path in CSV_FILES:
        count = update_csv_paths(csv_path, moved_paths)
        csv_updates += count
        if count:
            print(f"[OK] Cập nhật {count} đường dẫn trong {csv_path.relative_to(ROOT)}")

    update_config()

    pdfs = list(DEST.rglob("*.pdf"))
    print("\n===== KẾT QUẢ =====")
    print(f"File đã chuyển: {moved}")
    print(f"File trùng nội dung đã gộp: {duplicates}")
    print(f"Tổng PDF hiện ở đích: {len(pdfs)}")
    print(f"Thư mục đích: {DEST}")
    if moved == 0 and duplicates == 0 and pdfs:
        print("Các PDF có thể đã nằm sẵn trong thư mục đích.")
    print("Các CSV được sao lưu bằng đuôi .before_move.bak trước khi cập nhật.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

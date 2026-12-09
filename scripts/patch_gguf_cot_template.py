#!/usr/bin/env python3
"""In-place GGUF tokenizer.chat_template patcher (zero dependencies, <0.1s).

Locates the exact byte range of the `tokenizer.chat_template` string inside a
GGUF v2/v3 header and replaces it in place when the new template has the exact
same UTF-8 byte length (so file size, alignment, and all tensor offsets remain
byte-for-byte untouched).

Usage:
  python patch_gguf_cot_template.py --gguf model.gguf --template chat_template_zh.jinja --check
  python patch_gguf_cot_template.py --gguf model.gguf --template chat_template_zh.jinja --apply
  python patch_gguf_cot_template.py --gguf model.gguf --template model.gguf.chat_template.orig.jinja --apply
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from pathlib import Path

GGUF_MAGIC = b"GGUF"

# GGUF value type IDs (ggml/gguf spec)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

SCALAR_SIZES = {
    GGUF_TYPE_UINT8: 1,
    GGUF_TYPE_INT8: 1,
    GGUF_TYPE_UINT16: 2,
    GGUF_TYPE_INT16: 2,
    GGUF_TYPE_UINT32: 4,
    GGUF_TYPE_INT32: 4,
    GGUF_TYPE_FLOAT32: 4,
    GGUF_TYPE_BOOL: 1,
    GGUF_TYPE_UINT64: 8,
    GGUF_TYPE_INT64: 8,
    GGUF_TYPE_FLOAT64: 8,
}


def read_exact(fp, n: int) -> bytes:
    buf = fp.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF while reading {n} bytes")
    return buf


def read_u32(fp) -> int:
    return struct.unpack("<I", read_exact(fp, 4))[0]


def read_u64(fp) -> int:
    return struct.unpack("<Q", read_exact(fp, 8))[0]


def read_string_span(fp) -> tuple[int, int, bytes]:
    """Read a GGUF string and return (data_offset, byte_length, raw_bytes)."""
    n = read_u64(fp)
    off = fp.tell()
    raw = read_exact(fp, n)
    return off, n, raw


def skip_value(fp, vtype: int) -> None:
    """Advance file cursor past a single GGUF metadata value."""
    if vtype in SCALAR_SIZES:
        fp.seek(SCALAR_SIZES[vtype], 1)
        return
    if vtype == GGUF_TYPE_STRING:
        n = read_u64(fp)
        fp.seek(n, 1)
        return
    if vtype == GGUF_TYPE_ARRAY:
        elem_type = read_u32(fp)
        count = read_u64(fp)
        if elem_type in SCALAR_SIZES:
            fp.seek(SCALAR_SIZES[elem_type] * count, 1)
        else:
            for _ in range(count):
                skip_value(fp, elem_type)
        return
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def locate_chat_template(gguf_path: Path) -> tuple[int, int, bytes]:
    """Parse GGUF header and return (offset, byte_len, current_bytes) of tokenizer.chat_template."""
    with gguf_path.open("rb") as fp:
        magic = read_exact(fp, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (magic={magic!r}): {gguf_path}")
        version = read_u32(fp)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3)")
        _n_tensors = read_u64(fp)
        n_kv = read_u64(fp)

        for _ in range(n_kv):
            _, _, key_raw = read_string_span(fp)
            key = key_raw.decode("utf-8", errors="replace")
            vtype = read_u32(fp)
            if key == "tokenizer.chat_template":
                if vtype != GGUF_TYPE_STRING:
                    raise ValueError(f"tokenizer.chat_template has non-string type {vtype}")
                return read_string_span(fp)
            skip_value(fp, vtype)

    raise KeyError(f"tokenizer.chat_template not found in {gguf_path}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Inspect or patch tokenizer.chat_template in-place inside a GGUF file."
    )
    ap.add_argument("--gguf", type=Path, required=True, help="Target GGUF file path")
    ap.add_argument("--template", type=Path, help="Replacement Jinja template file (exact UTF-8 byte length required)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Read-only inspection and length validation")
    mode.add_argument("--apply", action="store_true", help="Write replacement template in place")
    ap.add_argument("--no-backup", action="store_true", help="Skip saving .chat_template.orig.jinja backup")
    args = ap.parse_args()

    if not args.gguf.is_file():
        sys.exit(f"ERROR: GGUF file not found: {args.gguf}")

    off, cur_len, cur_raw = locate_chat_template(args.gguf)
    cur_sha = sha256_bytes(cur_raw)
    print(f"[INFO] {args.gguf.name}: offset={off}, bytes={cur_len}, sha256={cur_sha[:16]}")

    if args.template is None:
        if args.apply:
            sys.exit("ERROR: --template is required with --apply")
        return 0

    if not args.template.is_file():
        sys.exit(f"ERROR: Template file not found: {args.template}")

    # Normalize CRLF to LF if the existing GGUF template uses LF
    new_raw = args.template.read_bytes()
    if b"\r\n" not in cur_raw and b"\r\n" in new_raw:
        new_raw = new_raw.replace(b"\r\n", b"\n")
    new_sha = sha256_bytes(new_raw)

    if len(new_raw) != cur_len:
        sys.exit(
            f"ERROR: Exact byte-length mismatch for in-place patch: "
            f"template={len(new_raw)} bytes vs GGUF slot={cur_len} bytes."
        )

    if cur_raw == new_raw:
        print(f"[OK] Already patched (sha256={new_sha[:16]}). Nothing to change.")
        return 0

    if args.check:
        print(f"[CHECK OK] Ready to patch {args.gguf.name}: {cur_sha[:16]} -> {new_sha[:16]} ({cur_len} bytes)")
        return 0

    # Backup original template before writing
    if not args.no_backup:
        bak = args.gguf.with_name(args.gguf.name + ".chat_template.orig.jinja")
        if not bak.exists():
            bak.write_bytes(cur_raw)
            print(f"[BACKUP] Saved original template to {bak.name}")

    orig_size = args.gguf.stat().st_size
    with args.gguf.open("r+b", buffering=0) as fp:
        fp.seek(off)
        written = fp.write(new_raw)
        if written != cur_len:
            raise IOError(f"Short write: {written} != {cur_len}")

    # Read back and verify integrity
    assert args.gguf.stat().st_size == orig_size, "GGUF file size changed unexpectedly!"
    off2, len2, verify_raw = locate_chat_template(args.gguf)
    assert off2 == off and len2 == cur_len and verify_raw == new_raw, "Read-back verification failed!"
    print(f"[PATCH OK] {args.gguf.name}: {cur_sha[:16]} -> {sha256_bytes(verify_raw)[:16]} ({len2} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

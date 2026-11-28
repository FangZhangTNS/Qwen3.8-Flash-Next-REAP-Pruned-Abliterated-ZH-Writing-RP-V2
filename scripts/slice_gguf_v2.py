#!/usr/bin/env python3
"""V2 Lossless byte-level MoE expert slicer & embedded chat_template fixer for GGUF v3 (Qwen4Exp).

Upgrades over V1 slice_gguf_experts.py:
1. Embeds the fixed tokenizer.chat_template directly into GGUF metadata (replacing
   {%- generation %} -> {#- generation #} and {%- endgeneration %} -> {#- endgeneration #})
   and validates it with Jinja2 so both Strata and upstream llama.cpp work with zero
   external --chat-template-file.
2. Supports --patch-template-inplace <gguf> for equal-length in-place patching of
   already-quantized GGUFs (e.g., huihui512-IQ4_XS.gguf).
3. Preserves exact byte-level expert slicing + Strata STRP profile derivation.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

_strata_candidates = [
    Path(os.environ["STRATA_TOOLS_DIR"]) if os.environ.get("STRATA_TOOLS_DIR") else Path("strata_tools"),
    Path.cwd() / "strata_tools",
]
for _cand in _strata_candidates:
    if (_cand / "gguf_reader.py").exists():
        sys.path.insert(0, str(_cand))
        break
import gguf_reader

GGUF_MAGIC = 0x46554747
MOE_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_exps|ffn_up_exps|ffn_down_exps|ffn_gate_inp)\.weight$")
CHUNK_BYTES = 32 * 1024 * 1024


def align_up(offset: int, alignment: int) -> int:
    return (offset + alignment - 1) // alignment * alignment


def fix_chat_template(tmpl: str) -> str:
    fixed = tmpl.replace("{%- generation %}", "{#- generation #}")
    fixed = fixed.replace("{%- endgeneration %}", "{#- endgeneration #}")
    assert "{%- generation %}" not in fixed and "{%- endgeneration %}" not in fixed
    # Validate syntax with Jinja2 if available
    try:
        import jinja2
        env = jinja2.Environment()
        env.from_string(fixed)
    except ImportError:
        pass
    return fixed


def read_raw_kv_block(path: Path):
    with path.open("rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", f.read(24))
        assert magic == GGUF_MAGIC and version == 3, f"Unsupported GGUF: magic={magic:#x} v={version}"

        def read_str_raw():
            nb = f.read(8)
            (n,) = struct.unpack("<Q", nb)
            sb = f.read(n)
            return sb.decode("utf-8", "replace"), nb + sb

        def read_val_raw(vtype: int):
            name, sz = gguf_reader.GGUF_META[vtype]
            if name == "string":
                _, raw = read_str_raw()
                return raw
            if name == "array":
                hdr = f.read(12)
                et, count = struct.unpack("<IQ", hdr)
                ename, esz = gguf_reader.GGUF_META[et]
                if ename == "string":
                    parts = [hdr]
                    for _ in range(count):
                        _, sraw = read_str_raw()
                        parts.append(sraw)
                    return b"".join(parts)
                return hdr + f.read(count * esz)
            return f.read(sz)

        kvs = []
        alignment = 32
        for _ in range(n_kv):
            key, key_raw = read_str_raw()
            vtype_raw = f.read(4)
            (vtype,) = struct.unpack("<I", vtype_raw)
            val_offset = f.tell()
            val_raw = read_val_raw(vtype)
            if key == "general.alignment":
                alignment = struct.unpack("<I", val_raw)[0]
            kvs.append((key, key_raw, vtype, vtype_raw, val_raw, val_offset))

        tensors = []
        for _ in range(n_tensors):
            name, _ = read_str_raw()
            (n_dims,) = struct.unpack("<I", f.read(4))
            shape = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
            type_id, offset = struct.unpack("<IQ", f.read(12))
            type_name = gguf_reader.GGML_TYPES.get(type_id, f"type{type_id}")
            tensors.append(gguf_reader.TensorInfo(name, shape, type_id, type_name, offset))

        data_start = align_up(f.tell(), alignment)
    return version, alignment, kvs, tensors, data_start


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def patch_template_inplace(gguf_path: Path):
    """In-place equal-length byte replacement of tokenizer.chat_template in GGUF header."""
    version, alignment, kvs, tensors, data_start = read_raw_kv_block(gguf_path)
    target = None
    for key, key_raw, vtype, vtype_raw, val_raw, val_offset in kvs:
        if key == "tokenizer.chat_template":
            target = (val_raw, val_offset)
            break
    assert target is not None, f"tokenizer.chat_template not found in {gguf_path}"
    val_raw, val_offset = target
    orig_len = struct.unpack("<Q", val_raw[:8])[0]
    orig_str = val_raw[8:8 + orig_len].decode("utf-8")
    fixed_str = fix_chat_template(orig_str)
    fixed_bytes = fixed_str.encode("utf-8")
    assert len(fixed_bytes) == orig_len, f"Length mismatch: {len(fixed_bytes)} != {orig_len}"
    if fixed_str == orig_str:
        print(f"ALREADY FIXED: {gguf_path}")
        return
    with gguf_path.open("r+b") as f:
        f.seek(val_offset + 8)
        f.write(fixed_bytes)
        f.flush()
        os.fsync(f.fileno())
    # Verify back
    g = gguf_reader.GGUFFile(gguf_path)
    t_after = g.metadata["tokenizer.chat_template"]
    assert "{%- generation %}" not in t_after and "{%- endgeneration %}" not in t_after
    assert "{#- generation #}" in t_after
    print(f"PATCHED IN-PLACE OK: {gguf_path} (len={len(t_after)})")


def make_strp_profile(base_prof: Path, keep_layers: dict[int, list[int]], out_prof: Path):
    blob = base_prof.read_bytes()
    assert blob[:4] == b"STRP", f"{base_prof} missing STRP magic"
    version, n_layers, n_expert, slots, n_ranked = struct.unpack("<5I", blob[4:24])
    assert slots == n_layers * n_expert
    pairs_raw = blob[24:24 + n_ranked * 4]
    counts_raw = blob[24 + n_ranked * 4:24 + n_ranked * 8]

    k = len(keep_layers[0])
    remap = {il: {old: new for new, old in enumerate(keep_layers[il])} for il in range(n_layers)}
    out_pairs = []
    out_counts = []
    seen = set()
    for i in range(n_ranked):
        l, e = struct.unpack_from("<HH", pairs_raw, i * 4)
        c = struct.unpack_from("<I", counts_raw, i * 4)[0] if len(counts_raw) >= (i + 1) * 4 else 0
        m = remap[l]
        if e in m:
            ne = m[e]
            out_pairs.append((l, ne))
            out_counts.append(c)
            seen.add((l, ne))
    for l in range(n_layers):
        for ne in range(k):
            if (l, ne) not in seen:
                out_pairs.append((l, ne))
                out_counts.append(0)

    n_out = len(out_pairs)
    assert n_out == n_layers * k
    out_prof.parent.mkdir(parents=True, exist_ok=True)
    with out_prof.open("wb") as f:
        f.write(b"STRP")
        f.write(struct.pack("<5I", version, n_layers, k, n_layers * k, n_out))
        for l, ne in out_pairs:
            f.write(struct.pack("<HH", l, ne))
        for c in out_counts:
            f.write(struct.pack("<I", c))
    print(f"Wrote STRP profile: {out_prof} ({n_layers}x{k}, {n_out} pairs)")


class TcpStreamWriter:
    """Zero-local-disk sequential stream directly into a remote host receiver over raw TCP."""
    def __init__(self, host: str, port: int, remote_path: str, user: str | None = None):
        user = user or os.environ.get("SSH_USER", "user")
        self.host, self.port, self.remote_path, self.user = host, port, remote_path, user
        self.pos = 0
        recv_script = os.environ.get("LAN_RECV_SCRIPT", "lan_recv.py")
        subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", f"{user}@{host}",
             f"nohup python3 {recv_script} {port} {remote_path} >/tmp/lan_recv_{port}.log 2>&1 </dev/null & sleep 0.5"],
            check=True,
        )
        sock = None
        for _ in range(25):
            try:
                sock = socket.create_connection((host, port), timeout=10)
                break
            except OSError:
                time.sleep(0.3)
        assert sock is not None, f"Failed TCP connect {host}:{port}"
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
        self.sock = sock

    def write(self, data: bytes | bytearray | memoryview):
        self.sock.sendall(data)
        self.pos += len(data)
        return len(data)

    def tell(self) -> int:
        return self.pos

    def flush(self):
        pass

    def fileno(self) -> int:
        return -1

    def close(self):
        self.sock.shutdown(socket.SHUT_WR)
        self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def slice_gguf(src: Path, indices_path: Path, dst: Path | None, name_suffix: str | None = None,
               custom_name: str | None = None, verify_only: bool = False,
               reuse_ple_from: Path | None = None, dst_tcp: tuple[str, int, str] | None = None):
    t0 = time.time()
    idx_data = json.loads(indices_path.read_text(encoding="utf-8"))
    layers_raw = idx_data["layers"]
    keep_layers: dict[int, list[int]] = {}
    k_vals = set()
    for il_s, ids in layers_raw.items():
        il = int(il_s)
        ids_sorted = sorted(int(x) for x in ids)
        assert len(ids_sorted) == len(set(ids_sorted)), f"Duplicate IDs in layer {il}"
        assert all(0 <= x < 512 for x in ids_sorted), f"Out-of-range ID in layer {il}"
        keep_layers[il] = ids_sorted
        k_vals.add(len(ids_sorted))
    assert len(k_vals) == 1, f"Inconsistent k across layers: {k_vals}"
    k = k_vals.pop()
    assert len(keep_layers) == 48, f"Expected 48 layers, got {len(keep_layers)}"

    version, alignment, kvs, tensors, src_data_start = read_raw_kv_block(src)

    ple_override = None
    if reuse_ple_from is not None:
        g_ple = gguf_reader.GGUFFile(reuse_ple_from)
        t_ple = next(t for t in g_ple.tensors if t.name == "per_layer_token_embd.weight")
        assert t_ple.type_name == "IQ4_NL", f"Expected IQ4_NL PLE in {reuse_ple_from}, got {t_ple.type_name}"
        ple_override = (reuse_ple_from, g_ple.data_start + t_ple.offset, t_ple)

    new_tensors = []
    cur_off = 0
    sliced_count = 0
    for t in tensors:
        if ple_override is not None and t.name == "per_layer_token_embd.weight":
            t_ple = ple_override[2]
            assert list(t_ple.shape) == list(t.shape), f"PLE shape mismatch {t_ple.shape} vs {t.shape}"
            new_nbytes = t_ple.expected_bytes()
            new_tensors.append((t_ple, list(t_ple.shape), cur_off, new_nbytes, None, 0, "PLE"))
            cur_off = align_up(cur_off + new_nbytes, alignment)
            continue
        src_nbytes = t.expected_bytes()
        assert src_nbytes is not None, f"Unknown byte size for tensor {t.name} ({t.type_name})"
        m = MOE_RE.match(t.name)
        if m:
            il = int(m.group(1))
            assert t.shape[-1] == 512, f"Expected last dim 512 for {t.name}, got {t.shape}"
            assert src_nbytes % 512 == 0, f"{t.name} bytes {src_nbytes} not divisible by 512"
            per_exp = src_nbytes // 512
            new_shape = list(t.shape[:-1]) + [k]
            new_nbytes = per_exp * k
            sliced_count += 1
            new_tensors.append((t, new_shape, cur_off, new_nbytes, il, per_exp, "SRC"))
        else:
            new_tensors.append((t, list(t.shape), cur_off, src_nbytes, None, 0, "SRC"))
            new_nbytes = src_nbytes
        cur_off = align_up(cur_off + new_nbytes, alignment)

    assert sliced_count == 48 * 4, f"Expected 192 sliced MoE tensors, got {sliced_count}"

    out_kvs = []
    found_ec = False
    found_tmpl = False
    for key, key_raw, vtype, vtype_raw, val_raw, _ in kvs:
        if key == "qwen4exp.expert_count":
            assert vtype == 4, f"Expected u32 for expert_count, got {vtype}"
            val_raw = struct.pack("<I", k)
            found_ec = True
        elif key == "general.name":
            if custom_name:
                val_raw = pack_str(custom_name)
            elif name_suffix:
                orig_len = struct.unpack("<Q", val_raw[:8])[0]
                orig_name = val_raw[8:8 + orig_len].decode("utf-8", "replace")
                val_raw = pack_str(f"{orig_name}-{name_suffix}")
        elif key == "tokenizer.chat_template":
            orig_len = struct.unpack("<Q", val_raw[:8])[0]
            orig_tmpl = val_raw[8:8 + orig_len].decode("utf-8")
            val_raw = pack_str(fix_chat_template(orig_tmpl))
            found_tmpl = True
        out_kvs.append((key_raw, vtype_raw, val_raw))
    assert found_ec, "qwen4exp.expert_count not found in metadata"
    assert found_tmpl, "tokenizer.chat_template not found in metadata"

    hdr = bytearray()
    hdr += struct.pack("<IIQQ", GGUF_MAGIC, version, len(new_tensors), len(out_kvs))
    for key_raw, vtype_raw, val_raw in out_kvs:
        hdr += key_raw + vtype_raw + val_raw
    for t, new_shape, new_off, _, _, _, _ in new_tensors:
        hdr += pack_str(t.name)
        hdr += struct.pack("<I", len(new_shape))
        hdr += struct.pack(f"<{len(new_shape)}Q", *new_shape)
        hdr += struct.pack("<IQ", t.type_id, new_off)

    dst_data_start = align_up(len(hdr), alignment)
    total_size = dst_data_start + cur_off
    ple_tag = f" | PLE=IQ4_NL({reuse_ple_from.name})" if ple_override else ""
    dst_label = f"tcp://{dst_tcp[0]}:{dst_tcp[1]}{dst_tcp[2]}" if dst_tcp else str(dst)
    print(f"Plan: {src.name} -> {dst_label} | k={k} | tensors={len(new_tensors)} (sliced={sliced_count}) | "
          f"out_size={total_size / (1024**3):.2f} GiB | chat_template=FIXED{ple_tag}", flush=True)

    if verify_only:
        return keep_layers, k

    if dst is not None and not dst_tcp:
        dst.parent.mkdir(parents=True, exist_ok=True)
    fple = ple_override[0].open("rb") if ple_override else None
    out_cm = TcpStreamWriter(*dst_tcp) if dst_tcp else dst.open("wb")
    try:
      with src.open("rb") as fin, out_cm as fout:
        fout.write(hdr)
        if dst_data_start > len(hdr):
            fout.write(b"\x00" * (dst_data_start - len(hdr)))

        written_gb_mark = 0
        last_sync_pos = 0
        sync_step = 256 * 1024 * 1024
        out_fd = fout.fileno()
        for idx_t, (t, new_shape, new_off, new_nbytes, il, per_exp, origin) in enumerate(new_tensors):
            expected_pos = dst_data_start + new_off
            cur_pos = fout.tell()
            if expected_pos > cur_pos:
                fout.write(b"\x00" * (expected_pos - cur_pos))
            elif expected_pos != cur_pos:
                raise RuntimeError(f"Offset mismatch at {t.name}: cur={cur_pos} expected={expected_pos}")

            if origin == "PLE":
                fple.seek(ple_override[1])
                rem = new_nbytes
                while rem > 0:
                    chunk = fple.read(min(rem, CHUNK_BYTES))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading PLE {t.name}")
                    fout.write(chunk)
                    rem -= len(chunk)
            elif il is None:
                src_base = src_data_start + t.offset
                fin.seek(src_base)
                rem = new_nbytes
                while rem > 0:
                    chunk = fin.read(min(rem, CHUNK_BYTES))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading {t.name}")
                    fout.write(chunk)
                    rem -= len(chunk)
                    if fout.tell() - last_sync_pos >= sync_step:
                        fout.flush()
                        if hasattr(os, "fdatasync"):
                            os.fdatasync(out_fd)
                        if hasattr(os, "posix_fadvise"):
                            os.posix_fadvise(out_fd, last_sync_pos, fout.tell() - last_sync_pos, os.POSIX_FADV_DONTNEED)
                        last_sync_pos = fout.tell()
            else:
                src_base = src_data_start + t.offset
                for eid in keep_layers[il]:
                    fin.seek(src_base + eid * per_exp)
                    data = fin.read(per_exp)
                    if len(data) != per_exp:
                        raise EOFError(f"Short read {t.name} expert {eid}")
                    fout.write(data)
                if fout.tell() - last_sync_pos >= sync_step:
                    fout.flush()
                    if hasattr(os, "fdatasync"):
                        os.fdatasync(out_fd)
                    if hasattr(os, "posix_fadvise"):
                        os.posix_fadvise(out_fd, last_sync_pos, fout.tell() - last_sync_pos, os.POSIX_FADV_DONTNEED)
                    last_sync_pos = fout.tell()

            gb_now = fout.tell() // (5 * 1024**3)
            if gb_now > written_gb_mark:
                written_gb_mark = gb_now
                dt = time.time() - t0
                print(f"  progress: {fout.tell()/(1024**3):.1f}/{total_size/(1024**3):.1f} GiB "
                      f"({idx_t+1}/{len(new_tensors)} tensors, {dt:.0f}s)", flush=True)

        if fout.tell() < total_size:
            fout.write(b"\x00" * (total_size - fout.tell()))
    finally:
        if fple is not None:
            fple.close()

    dt = time.time() - t0
    if dst_tcp:
        time.sleep(1.0)
        ssh_user = os.environ.get("SSH_USER", "user")
        rem_sz = int(subprocess.check_output(
            ["ssh", "-o", "ConnectTimeout=10", f"{ssh_user}@{dst_tcp[0]}", f"stat -c %s {dst_tcp[2]}"],
            text=True,
        ).strip())
        assert rem_sz == total_size, f"Remote size mismatch: {rem_sz} != {total_size}"
        print(f"STREAM_VERIFIED OK: {dst_label} ({total_size/(1024**3):.2f} GiB in {dt:.1f}s = {total_size/1048576/dt:.1f} MB/s, k={k}, embedded_template=FIXED)", flush=True)
        return keep_layers, k

    print(f"Write complete in {dt:.1f}s. Verifying with Strata GGUFFile...", flush=True)
    g_out = gguf_reader.GGUFFile(dst)
    assert g_out.metadata["qwen4exp.expert_count"] == k
    assert g_out.metadata["qwen4exp.expert_used_count"] == 10
    assert "{%- generation %}" not in g_out.metadata["tokenizer.chat_template"]
    assert "{#- generation #}" in g_out.metadata["tokenizer.chat_template"]
    assert len(g_out.tensors) == len(tensors)
    assert os.path.getsize(dst) == total_size

    g_src = gguf_reader.GGUFFile(src)
    src_map = {t.name: t for t in g_src.tensors}
    out_map = {t.name: t for t in g_out.tensors}
    with src.open("rb") as fs, dst.open("rb") as fd:
        for il in (0, 23, 47):
            for fam in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_inp"):
                tname = f"blk.{il}.{fam}.weight"
                ts, td = src_map[tname], out_map[tname]
                assert td.shape[-1] == k
                pe = ts.expected_bytes() // 512
                for new_i in (0, k // 2, k - 1):
                    old_i = keep_layers[il][new_i]
                    fs.seek(g_src.data_start + ts.offset + old_i * pe)
                    fd.seek(g_out.data_start + td.offset + new_i * pe)
                    assert fs.read(min(pe, 4096)) == fd.read(min(pe, 4096))
        ts, td = src_map["blk.3.attn_k.weight"], out_map["blk.3.attn_k.weight"]
        fs.seek(g_src.data_start + ts.offset)
        fd.seek(g_out.data_start + td.offset)
        assert fs.read(4096) == fd.read(4096)

    print(f"VERIFIED OK: {dst} ({total_size/(1024**3):.2f} GiB, k={k}, embedded_template=FIXED)")
    return keep_layers, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None)
    ap.add_argument("--indices", default=None)
    ap.add_argument("--dst", default=None)
    ap.add_argument("--name-suffix", default=None)
    ap.add_argument("--custom-name", default=None)
    ap.add_argument("--base-profile", default=os.environ.get("STRATA_BASE_PROFILE", "expert-profile.bin"))
    ap.add_argument("--out-profile", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--patch-template-inplace", default=None)
    ap.add_argument("--reuse-ple-from", default=None, help="Reuse already-IQ4_NL per_layer_token_embd.weight from this GGUF (5x faster quant, bit-identical)")
    ap.add_argument("--dst-tcp", default=None, help="Stream directly to remote host via raw TCP: host:port:/remote/path (0 local disk writes)")
    args = ap.parse_args()

    if args.patch_template_inplace:
        patch_template_inplace(Path(args.patch_template_inplace))
        return

    assert args.src and args.indices and (args.dst or args.dst_tcp)
    dst_tcp_tup = None
    if args.dst_tcp:
        h, p_s, rp = args.dst_tcp.split(":", 2)
        dst_tcp_tup = (h, int(p_s), rp)
    keep_layers, _ = slice_gguf(
        Path(args.src), Path(args.indices), Path(args.dst) if args.dst else None,
        name_suffix=args.name_suffix, custom_name=args.custom_name, verify_only=args.dry_run,
        reuse_ple_from=Path(args.reuse_ple_from) if args.reuse_ple_from else None,
        dst_tcp=dst_tcp_tup,
    )
    if args.out_profile and not args.dry_run:
        make_strp_profile(Path(args.base_profile), keep_layers, Path(args.out_profile))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""V2 Mask Builder with ICLR 2026 Super Experts Whitelist + M2d / M3_submod / tool-loop comparison.

Inputs:
  --dump-full     4-array binary [score, count, prob, ean] from LLAMA_DUMP_EXPERTS on calib_full
  --dump-switch   4-array binary from LLAMA_DUMP_EXPERTS on calib_switch
  --super-full    3-array binary [max_abs, max_l2, sum_sq] from LLAMA_DUMP_SUPER on calib_full
  --topk-probe    Optional per-token topk dump for M3 concave submodular coverage
  --dump-tool-full   Optional routing dump on calib_full_tool (for G3 tool-loop branch)
  --dump-tool-switch Optional routing dump on calib_switch_tool
  --super-tool-full  Optional super dump on calib_full_tool
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
import numpy as np

L, E, U = 48, 512, 10
N = L * E


def load_dump(p: Path):
    raw = p.read_bytes()
    assert len(raw) >= N * 32, f"{p}: too small ({len(raw)})"
    score = np.frombuffer(raw, np.float64, count=N, offset=0).reshape(L, E)
    count = np.frombuffer(raw, np.int64, count=N, offset=N * 8).reshape(L, E)
    prob = np.frombuffer(raw, np.float64, count=N, offset=N * 16).reshape(L, E)
    ean = np.frombuffer(raw, np.float64, count=N, offset=N * 24).reshape(L, E)
    return score, count, prob, ean


def load_super(p: Path):
    raw = p.read_bytes()
    assert len(raw) >= N * 24, f"{p}: too small ({len(raw)})"
    max_abs = np.frombuffer(raw, np.float64, count=N, offset=0).reshape(L, E)
    max_l2 = np.frombuffer(raw, np.float64, count=N, offset=N * 8).reshape(L, E)
    sum_sq = np.frombuffer(raw, np.float64, count=N, offset=N * 16).reshape(L, E)
    return max_abs, max_l2, sum_sq


def load_topk(p: Path):
    raw = p.read_bytes()
    l, t, u, e = struct.unpack("<4i", raw[:16])
    ids = np.frombuffer(raw, np.int32, count=l * t * u, offset=16).reshape(l, t, u)
    g = np.frombuffer(raw, np.float32, count=l * t * u, offset=16 + l * t * u * 4).reshape(l, t, u)
    return l, t, u, e, ids, g


def detect_super_experts(max_abs: np.ndarray, max_l2: np.ndarray, count: np.ndarray,
                         ratio_thresh: float = 5.0, max_per_layer: int = 4) -> tuple[dict[int, list[int]], list[dict]]:
    """Detect Super Experts via massive ffn_down_exps L_inf / L2 activation outliers (ICLR 2026)."""
    wl: dict[int, list[int]] = {}
    records: list[dict] = []
    for il in range(L):
        active = count[il] > 0
        if active.sum() < 10:
            wl[il] = []
            continue
        med_abs = float(np.median(max_abs[il, active]))
        med_l2 = float(np.median(max_l2[il, active]))
        ratios_abs = max_abs[il] / max(med_abs, 1e-12)
        ratios_l2 = max_l2[il] / max(med_l2, 1e-12)
        # Combined outlier score: primarily L_inf massive activation, supported by L2 spike
        cands = []
        for e in range(E):
            if count[il, e] <= 0:
                continue
            if ratios_abs[e] >= ratio_thresh or ratios_l2[e] >= ratio_thresh:
                cands.append((float(max(ratios_abs[e], ratios_l2[e])), int(e),
                              float(max_abs[il, e]), float(ratios_abs[e]),
                              float(max_l2[il, e]), float(ratios_l2[e]), int(count[il, e])))
        cands.sort(reverse=True)
        chosen = cands[:max_per_layer]
        wl[il] = sorted(x[1] for x in chosen)
        for score, eid, ma, ra, ml2, rl2, cnt in chosen:
            records.append({
                "layer": il, "expert": eid, "max_abs": round(ma, 3), "ratio_abs": round(ra, 2),
                "max_l2": round(ml2, 3), "ratio_l2": round(rl2, 2), "count": cnt,
            })
    return wl, records


def norm_damp(s: np.ndarray, c: np.ndarray, gamma: float) -> np.ndarray:
    d = np.where(c > 0, s / np.power(np.maximum(c, 1), gamma), 0.0)
    return d / np.maximum(d.sum(1, keepdims=True), 1e-12)


def select_topk_with_whitelist(sal: np.ndarray, k: int, wl: dict[int, list[int]] | None = None) -> np.ndarray:
    kb = np.zeros((L, E), dtype=bool)
    for il in range(L):
        forced = set(wl.get(il, [])) if wl else set()
        assert len(forced) <= k
        for eid in forced:
            kb[il, eid] = True
        order = np.argsort(-sal[il])
        rem = k - len(forced)
        for eid in order:
            if rem <= 0:
                break
            if not kb[il, eid]:
                kb[il, eid] = True
                rem -= 1
        assert int(kb[il].sum()) == k
    return kb


def greedy_submodular_layer(ids_l: np.ndarray, gate_l: np.ndarray, base_score_l: np.ndarray,
                            k: int, forced: list[int], gamma: float = 0.5) -> list[int]:
    t_count, u = ids_l.shape
    gn = gate_l.astype(np.float64)
    gn = gn / np.maximum(gn.sum(1, keepdims=True), 1e-12)

    inv_t = [[] for _ in range(E)]
    inv_w = [[] for _ in range(E)]
    for ti in range(t_count):
        for s in range(u):
            e = int(ids_l[ti, s])
            if 0 <= e < E:
                inv_t[e].append(ti)
                inv_w[e].append(gn[ti, s])
    inv_t = [np.array(x, dtype=np.int32) for x in inv_t]
    inv_w = [np.array(x, dtype=np.float64) for x in inv_w]

    bs = base_score_l / max(base_score_l.sum(), 1e-12)
    eps = 0.05 * t_count

    cov = np.zeros(t_count, dtype=np.float64)
    avail = np.ones(E, dtype=bool)
    chosen = []
    for e in forced:
        chosen.append(e)
        avail[e] = False
        if inv_t[e].size > 0:
            cov[inv_t[e]] += inv_w[e]

    while len(chosen) < k:
        best_e = -1
        best_gain = -1.0
        for e in range(E):
            if not avail[e]:
                continue
            ts = inv_t[e]
            if ts.size > 0:
                ws = inv_w[e]
                c_old = cov[ts]
                gain = float(np.sum(np.power(c_old + ws, gamma) - np.power(c_old, gamma))) + eps * float(bs[e])
            else:
                gain = eps * float(bs[e])
            if gain > best_gain:
                best_gain = gain
                best_e = e
        chosen.append(best_e)
        avail[best_e] = False
        if inv_t[best_e].size > 0:
            cov[inv_t[best_e]] += inv_w[best_e]
    return sorted(chosen)


def save_mask(kb: np.ndarray, path: Path, meta: dict):
    layers = {str(il): [int(i) for i in np.where(kb[il])[0]] for il in range(L)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "layers": layers}, indent=1), encoding="utf-8")


def jaccard_avg(a: np.ndarray, b: np.ndarray) -> float:
    inter = (a & b).sum(1)
    union = (a | b).sum(1)
    return float(np.mean(inter / np.maximum(union, 1)) * 100.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["zh", "en"])
    ap.add_argument("--dump-full", required=True)
    ap.add_argument("--dump-switch", required=True)
    ap.add_argument("--super-full", required=True)
    ap.add_argument("--topk-probe", default=None)
    ap.add_argument("--dump-tool-full", default=None)
    ap.add_argument("--dump-tool-switch", default=None)
    ap.add_argument("--super-tool-full", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--keep", type=int, nargs="+", default=[256, 192, 128])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sf, cf, pf, ef = load_dump(Path(args.dump_full))
    ss, cs, ps, es = load_dump(Path(args.dump_switch))
    ma, ml2, sq = load_super(Path(args.super_full))

    # Sanity guard against ffn_moe_down buffer overwrite bug (all layers returning identical max_abs/max_l2)
    layer_peaks = [(round(float(ma[il].max()), 4), round(float(ml2[il].max()), 4)) for il in range(L)]
    uniq_peaks = len(set(layer_peaks))
    print(f"[{args.lang.upper()}] ffn_moe_down sanity: {uniq_peaks}/48 unique layer peaks | global max_abs={ma.max():.3f} max_l2={ml2.max():.3f}")
    assert uniq_peaks >= 30, f"DIRTY BUFFER DETECTED in super_full! Only {uniq_peaks}/48 unique layer peaks: {layer_peaks[:8]}"
    assert float(ma.max()) > 1.5, f"Suspiciously low max_abs={ma.max():.3f}; check ggml_set_output(ffn_moe_down)!"

    print(f"[{args.lang.upper()}] full  : tok/layer={pf.sum(1).mean():.0f}, routed={cf.sum(1).mean():.0f}, zero_cnt={(cf==0).sum(1).mean():.1f}")
    print(f"[{args.lang.upper()}] switch: tok/layer={ps.sum(1).mean():.0f}, routed={cs.sum(1).mean():.0f}, zero_cnt={(cs==0).sum(1).mean():.1f}")

    wl, super_recs = detect_super_experts(ma, ml2, cf, ratio_thresh=5.0, max_per_layer=4)
    total_wl = sum(len(v) for v in wl.values())
    layers_with_wl = sum(1 for v in wl.values() if v)
    print(f"[{args.lang.upper()}] Super Experts detected: {total_wl} across {layers_with_wl}/48 layers")
    (out_dir / f"super_experts_{args.lang}.json").write_text(
        json.dumps({"lang": args.lang, "total": total_wl, "layers_with_super": layers_with_wl,
                    "whitelist": {str(k): v for k, v in wl.items()}, "records": super_recs}, indent=2),
        encoding="utf-8",
    )

    sal_m2d = norm_damp(sf, cf, 0.35) + 2.0 * norm_damp(ss, cs, 0.35)
    sal_m2d_g45 = norm_damp(sf, cf, 0.45) + 2.0 * norm_damp(ss, cs, 0.45)

    sal_tool = None
    wl_tool = None
    if args.dump_tool_full and args.dump_tool_switch:
        stf, ctf, ptf, _ = load_dump(Path(args.dump_tool_full))
        sts, cts, pts, _ = load_dump(Path(args.dump_tool_switch))
        sal_tool = norm_damp(stf, ctf, 0.35) + 2.0 * norm_damp(sts, cts, 0.35)
        if args.super_tool_full:
            mat, ml2t, _ = load_super(Path(args.super_tool_full))
            wl_tool, _ = detect_super_experts(mat, ml2t, ctf, ratio_thresh=5.0, max_per_layer=4)
        else:
            wl_tool = wl
        print(f"[{args.lang.upper()}] tool  : tok/layer={ptf.sum(1).mean():.0f}, routed={ctf.sum(1).mean():.0f}")

    id_p = g_p = None
    if args.topk_probe and Path(args.topk_probe).exists():
        _, tp, _, _, id_p, g_p = load_topk(Path(args.topk_probe))
        print(f"[{args.lang.upper()}] topk_probe: {tp} tokens")

    summary = {}
    for k in args.keep:
        m_base = select_topk_with_whitelist(sal_m2d, k, None)
        m_super = select_topk_with_whitelist(sal_m2d, k, wl)
        # Count how many super experts would have been dropped without whitelist
        dropped_without_wl = sum(1 for il in range(L) for eid in wl[il] if not m_base[il, eid])
        print(f"  k={k}: super_experts_rescued={dropped_without_wl}/{total_wl} | Jacc(base,super)={jaccard_avg(m_base, m_super):.2f}%")

        save_mask(m_base, out_dir / f"v2_{args.lang}_M2d_base_k{k}.json",
                  {"lang": args.lang, "variant": "M2d_base", "k": k})
        save_mask(m_super, out_dir / f"v2_{args.lang}_M2d_super_k{k}.json",
                  {"lang": args.lang, "variant": "M2d_super", "k": k, "super_total": total_wl, "super_rescued": dropped_without_wl})
        m_super_g45 = select_topk_with_whitelist(sal_m2d_g45, k, wl)
        save_mask(m_super_g45, out_dir / f"v2_{args.lang}_M2d_super_g45_k{k}.json",
                  {"lang": args.lang, "variant": "M2d_super_g45", "k": k, "super_total": total_wl, "jacc_vs_g35": round(jaccard_avg(m_super, m_super_g45), 2)})

        k_sum = {"super_rescued": dropped_without_wl}
        if sal_tool is not None:
            m_tool = select_topk_with_whitelist(sal_tool, k, wl_tool)
            jt = jaccard_avg(m_super, m_tool)
            print(f"  k={k}: Jacc(M2d_super, M2d_super_tool)={jt:.2f}%")
            save_mask(m_tool, out_dir / f"v2_{args.lang}_M2d_super_tool_k{k}.json",
                      {"lang": args.lang, "variant": "M2d_super_tool", "k": k, "jacc_vs_pure": jt})
            k_sum["jacc_tool"] = round(jt, 2)

        if id_p is not None:
            m_sub = np.zeros((L, E), dtype=bool)
            for il in range(L):
                ch = greedy_submodular_layer(id_p[il], g_p[il], sal_m2d[il], k, wl[il], gamma=0.5)
                m_sub[il, ch] = True
            js = jaccard_avg(m_super, m_sub)
            print(f"  k={k}: Jacc(M2d_super, M3_submod_super)={js:.2f}%")
            save_mask(m_sub, out_dir / f"v2_{args.lang}_M3_submod_super_k{k}.json",
                      {"lang": args.lang, "variant": "M3_submod_super", "k": k, "jacc_vs_m2d": js})
            k_sum["jacc_m3"] = round(js, 2)

        summary[str(k)] = k_sum

    (out_dir / f"mask_summary_{args.lang}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"BUILD_MASKS_V2_DONE ({args.lang})")


if __name__ == "__main__":
    main()

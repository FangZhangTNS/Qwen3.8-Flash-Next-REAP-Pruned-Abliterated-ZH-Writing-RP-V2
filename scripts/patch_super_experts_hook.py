#!/usr/bin/env python3
"""Patch llama.cpp src/llama-context.cpp to add LLAMA_DUMP_SUPER=<path>.
Tracks per-(layer, expert) massive activation stats on ffn_moe_down-%d during the SAME forward pass:
  - max_abs [L, E] float64: max_{token, dim} |v[i]|   (ICLR 2026 Super Experts L_inf massive activation)
  - max_l2  [L, E] float64: max_{token} ||v||_2       (peak L2 norm outlier)
  - sum_sq  [L, E] float64: sum_{token} ||v||_2^2     (for variance/RMS outlier detection)
Zero change to existing LLAMA_DUMP_EXPERTS / LLAMA_DUMP_TOPK binary formats.

Usage:
  python scripts/patch_super_experts_hook.py /path/to/llama.cpp/src/llama-context.cpp
"""
import os
import shutil
import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("LLAMA_CONTEXT_CPP", "src/llama-context.cpp"))
BAK = SRC.with_suffix(SRC.suffix + ".bak_pre_super")

if not BAK.exists():
    shutil.copy2(SRC, BAK)
    print("Backed up to", BAK)

code = BAK.read_text(encoding="utf-8")

# 1. Add fields to expert_stats_state
old_fields = """    std::vector<double>  ean;    // sum of ||f_j(x)|| over routed tokens (REAP's 2nd term)"""
new_fields = """    std::vector<double>  ean;    // sum of ||f_j(x)|| over routed tokens (REAP's 2nd term)
    std::vector<double>  max_abs; // max_{t,i} |f_j(x)_i| (Super Experts massive activation)
    std::vector<double>  max_l2;  // max_t ||f_j(x)||_2
    std::vector<double>  sum_sq;  // sum_t ||f_j(x)||_2^2"""
assert old_fields in code, "old_fields not found"
code = code.replace(old_fields, new_fields, 1)

# 2. Write out LLAMA_DUMP_SUPER if env var is set
old_write_end = """        fwrite(ean.data(),   sizeof(double),  ean.size(),   f);
        fclose(f);"""
new_write_end = """        fwrite(ean.data(),   sizeof(double),  ean.size(),   f);
        fclose(f);

        const char * sp = getenv("LLAMA_DUMP_SUPER");
        if (sp != nullptr && sp[0] != 0 && !max_abs.empty()) {
            FILE * sf = fopen(sp, "wb");
            if (sf != nullptr) {
                fwrite(max_abs.data(), sizeof(double), max_abs.size(), sf);
                fwrite(max_l2.data(),  sizeof(double), max_l2.size(),  sf);
                fwrite(sum_sq.data(),  sizeof(double), sum_sq.size(),  sf);
                fclose(sf);
            }
        }"""
assert old_write_end in code, "old_write_end not found"
code = code.replace(old_write_end, new_write_end, 1)

# 3. Allocate vectors in dump_expert_stats
old_alloc = """        st.ean.assign((size_t) st.n_layer * st.n_expert, 0.0);"""
new_alloc = """        st.ean.assign((size_t) st.n_layer * st.n_expert, 0.0);
        st.max_abs.assign((size_t) st.n_layer * st.n_expert, 0.0);
        st.max_l2.assign((size_t) st.n_layer * st.n_expert, 0.0);
        st.sum_sq.assign((size_t) st.n_layer * st.n_expert, 0.0);"""
assert old_alloc in code, "old_alloc not found"
code = code.replace(old_alloc, new_alloc, 1)

# 4. Compute max_abs and max_l2 inside the ffn_moe_down loop
old_loop = """                double n2 = 0.0;
                for (int64_t i = 0; i < n_embd; ++i) {
                    n2 += (double) v[i] * (double) v[i];
                }
                const double nrm = sqrt(n2);
                const size_t slot = (size_t) il * st.n_expert + (size_t) e;
                const double g = (double) row[e] / denom;  // renormalised top-k gate
                st.ean[slot]   += nrm;                     // sum ||f|| over routed tokens
                st.score[slot] += g * nrm;                 // REAP numerator: sum g * ||f||
                st.count[slot] += 1;                       // routed-token count"""
new_loop = """                double n2 = 0.0;
                double linf = 0.0;
                for (int64_t i = 0; i < n_embd; ++i) {
                    const double val = (double) v[i];
                    const double av = val < 0.0 ? -val : val;
                    if (av > linf) linf = av;
                    n2 += val * val;
                }
                const double nrm = sqrt(n2);
                const size_t slot = (size_t) il * st.n_expert + (size_t) e;
                const double g = (double) row[e] / denom;  // renormalised top-k gate
                st.ean[slot]   += nrm;                     // sum ||f|| over routed tokens
                st.score[slot] += g * nrm;                 // REAP numerator: sum g * ||f||
                st.count[slot] += 1;                       // routed-token count
                if (linf > st.max_abs[slot]) st.max_abs[slot] = linf;
                if (nrm  > st.max_l2[slot])  st.max_l2[slot]  = nrm;
                st.sum_sq[slot] += n2;"""
assert old_loop in code, "old_loop not found"
code = code.replace(old_loop, new_loop, 1)

SRC.write_text(code, encoding="utf-8")
print("Patched", SRC, "with LLAMA_DUMP_SUPER successfully.")

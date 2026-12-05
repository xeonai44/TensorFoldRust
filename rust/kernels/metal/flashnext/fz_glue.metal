#include <metal_stdlib>
using namespace metal;
// meta: position of row 0, key capacity, rows
kernel void fz_kv_write(device const bfloat* kout [[buffer(0)]], device const bfloat* p [[buffer(1)]],
    device bfloat* keys [[buffer(2)]], device bfloat* vals [[buffer(3)]], device bfloat* raw [[buffer(4)]],
    constant uint* meta [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  const uint pos = meta[0], cap = meta[1], rows = meta[2];
  const uint r = i >> 9, j = i & 511;
  if (r >= rows) return;
  const uint at = ((j >> 8) * cap + pos + r) * 256 + (j & 255);
  keys[at] = kout[r * 512 + j];
  vals[at] = p[r * 13952 + 12800 + j];
  if (j < 128) raw[(pos + r) * 128 + j] = p[r * 13952 + 13824 + j];
}
kernel void fz_argmax(device const bfloat* logits [[buffer(0)]], device uint* out [[buffer(1)]],
    constant uint& n [[buffer(2)]], uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  device const bfloat* x = logits + row * n;
  float best = -INFINITY; uint at = 0xffffffffu;
  for (uint i = t; i < n; i += 1024) { const float v = float(x[i]); if (v > best) { best = v; at = i; } }
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o); const uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) { best = ob; at = oa; }
  }
  threadgroup float vb[32]; threadgroup uint va[32];
  if (lane == 0) { vb[sg] = best; va[sg] = at; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  best = vb[lane]; at = va[lane];
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o); const uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) { best = ob; at = oa; }
  }
  if (lane == 0) out[row] = at;
}
// x [R, 4 * 2560] = e [R, 2560] broadcast over the streams + hs [4R, 2560] (MLX's bf16 add)
kernel void fz_bcast_add(device const bfloat* e [[buffer(0)]], device const bfloat* hs [[buffer(1)]],
    device bfloat* x [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  x[i] = bfloat(float(e[(i / 10240) * 2560 + i % 2560]) + float(hs[i]));
}
kernel void fz_argmax_ids(device const bfloat* logits [[buffer(0)]], device uint* out [[buffer(1)]],
    constant uint& n [[buffer(2)]], device const uint* ids [[buffer(3)]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  float best = -INFINITY; uint at = 0xffffffffu;
  for (uint i = t; i < n; i += 1024) { const float v = float(logits[i]); if (v > best) { best = v; at = i; } }
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o); const uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) { best = ob; at = oa; }
  }
  threadgroup float vb[32]; threadgroup uint va[32];
  if (lane == 0) { vb[sg] = best; va[sg] = at; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  best = vb[lane]; at = va[lane];
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o); const uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) { best = ob; at = oa; }
  }
  if (lane == 0) out[0] = ids[at];
}
// NGramEmbedding.ids for a window: pm = history (2), eos, unused, multipliers (3), head sizes (16), offsets (16)
kernel void fz_ple_ids(device const uint* tok [[buffer(0)]], device const long* pm [[buffer(1)]],
    device uint* out [[buffer(2)]], constant uint& rows [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  const uint row = i / 16, hh = i % 16;
  if (row >= rows) return;
  long seq[18];
  seq[0] = pm[0]; seq[1] = pm[1];
  for (uint q = 0; q <= row; q++) seq[2 + q] = long(tok[q]);
  const long eos = pm[2];
  const uint at = 2 + row;
  long before = -1;
  for (uint q = 0; q < at; q++) if (seq[q] == eos) before = long(q);
  const long in_seg = long(at) - (before + 1);
  ulong mixed = 0;
  const uint ng = hh < 8 ? 2 : 3;
  for (uint q = 0; q < ng; q++) {
    const long sh = in_seg >= long(q) ? seq[at - q] : eos;
    const ulong term = ulong(sh) * ulong(pm[4 + q]);
    mixed = q == 0 ? term : (mixed ^ term);
  }
  const long size = pm[7 + hh];
  long mod = as_type<long>(mixed) % size;
  if (mod < 0) mod += size;
  out[row * 16 + hh] = uint(mod + pm[23 + hh]);
}
// dst[l][i] = src[l][(keep + base) row][i] for i < p.x words: kept DeltaNet states, the PLE tail, the MTP's row
kernel void fz_copy_kept(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
    device const int* ar [[buffer(2)]], constant uint4& p [[buffer(3)]], constant int& base [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.x) return;
  const uint row = uint(ar[0] + base);
  dst[gid.y * p.w + gid.x] = src[gid.y * p.z + row * p.y + gid.x];
}
// The MTP head's kept row (keep[0] - 1) of its attention output, streams and inject gates into row 0, in place
kernel void fz_mtp_take(device bfloat* aout [[buffer(0)]], device bfloat* h [[buffer(1)]], device bfloat* inj [[buffer(2)]],
    device const int* keep [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  const int k = keep[0] - 1;
  if (k <= 0) return;
  if (i < 6144) aout[i] = aout[k * 6144 + i];
  h[i] = h[k * 10240 + i];
  if (i < 4) inj[i] = inj[k * 4 + i];
}
// The round's verdict on the GPU: drafts kept, the emitted tokens to the ring, the next window's pending token,
// positions and n-gram history; ar = keep, target length, round, then the meta blocks the next round reads:
// the window's positions [4, 20), key counts [20, 36), cache meta [36, 39); the head's absorb [40, 56), [56, 72),
// [72, 75); chained draft j at 76 + 36 (j - 1): positions, key counts (16 each), cache meta.
// cfg = this window's rows, the next window's rows, cache capacity. The ring keeps 512 rounds of 20 words: keep,
// the drafts' source (1: copied, from ar[801]), the copy's match length (ar[802]), the emitted tokens; H, the
// token history (prompt, then every emitted token; its length in ar[800]), gets this round's.
kernel void fz_accept(device uint* wids [[buffer(0)]], device const uint* picks [[buffer(1)]],
    device int* ar [[buffer(2)]], device uint* ring [[buffer(3)]], device long* pm [[buffer(4)]],
    constant uint4& cfg [[buffer(5)]], device uint* H [[buffer(6)]], uint tid [[thread_position_in_grid]]) {
  if (tid != 0) return;
  const int W = int(cfg.x), Wn = int(cfg.y), cap = int(cfg.z);
  int keep = 1;
  while (keep < W && wids[keep] == picks[keep - 1]) keep++;
  const int round = ar[2], slot = (round & 511) * 20;
  ring[slot] = uint(keep);
  ring[slot + 1] = uint(ar[801]);
  ring[slot + 2] = uint(ar[802]);
  for (int i = 0; i < keep; i++) ring[slot + 3 + i] = picks[i];
  const int hl = ar[800];
  for (int i = 0; i < keep; i++) H[hl + i] = picks[i];
  ar[800] = hl + keep;
  for (int i = 0; i < keep; i++) { pm[0] = pm[1]; pm[1] = long(wids[i]); }
  const int t_old = ar[1], t_new = t_old + keep;
  ar[0] = keep; ar[1] = t_new; ar[2] = round + 1;
  for (int i = 0; i < 16; i++) {
    ar[4 + i] = i < Wn ? t_new + i : 0;
    ar[20 + i] = i < Wn ? t_new + i + 1 : 0;
    ar[40 + i] = i < W ? t_old + i : 0;
    ar[56 + i] = i < W ? t_old + i + 1 : 0;
  }
  ar[36] = t_new; ar[37] = cap; ar[38] = Wn;
  ar[72] = t_old; ar[73] = cap; ar[74] = W;
  for (int j = 1; j < Wn - 1; j++) {
    const int b = 76 + (j - 1) * 36;
    for (int i = 0; i < 16; i++) { ar[b + i] = 0; ar[b + 16 + i] = 0; }
    ar[b] = t_new + j - 1; ar[b + 16] = t_new + j;
    ar[b + 32] = t_new + j - 1; ar[b + 33] = cap; ar[b + 34] = 1;
  }
  wids[0] = picks[keep - 1];
}
// Copy drafts: the latest earlier occurrence of the longest suffix (cfg.y .. 8 tokens) of the history H[0, L);
// when there is one and it is at least cfg.z long or the tokens after it start with the head's first cfg.w drafts,
// they replace the drafts wids[1 .. cfg.x) (as many as follow it); ar[801] = 1 then, else 0; ar[802] the match
// length. One threadgroup of 1024.
kernel void fz_lookup(device const uint* H [[buffer(0)]], device int* ar [[buffer(1)]], device uint* wids [[buffer(2)]],
    constant uint4& cfg [[buffer(3)]], uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int L = ar[800], W = int(cfg.x), MINN = int(cfg.y), LONGN = int(cfg.z), AGREE = int(cfg.w);
  const uint last = H[L - 1];
  uint best = 0;
  for (int p = int(t); p < L - 1; p += 1024) {
    if (H[p] != last) continue;
    int n = 1;
    while (n < 8 && p - n >= 0 && H[p - n] == H[L - 1 - n]) n++;
    best = max(best, (uint(n) << 24) | uint(p + 1));
  }
  best = simd_max(best);
  threadgroup uint part[32];
  if (lane == 0) part[sg] = best;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t != 0) return;
  for (int i = 0; i < 32; i++) best = max(best, part[i]);
  const int n = int(best >> 24), p = int(best & 0xffffffu) - 1;
  ar[801] = 0;
  ar[802] = n;
  if (n < MINN || p < 0) return;
  if (n < LONGN)
    for (int i = 0; i < AGREE && i < W - 1; i++) if (p + 1 + i >= L || H[p + 1 + i] != wids[1 + i]) return;
  const int k = min(W - 1, L - 1 - p);
  for (int i = 0; i < k; i++) wids[1 + i] = H[p + 1 + i];
  ar[801] = 1;
}
// An expert row from [part][group][6 words] to [group][part][6 words] (FZ_XPACK): the lanes of one group read
// one block; the sums keep their order. d = (parts, groups a part).
[[kernel]] void fz_repack_w(device uint* W [[buffer(0)]], constant uint2& d [[buffer(1)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup uint tmp[480];
  const uint n = d.x * d.y * 6;
  device uint* w = W + size_t(row) * n;
  for (uint i = t; i < n; i += 128) tmp[i] = w[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = t; i < n; i += 128) {
    const uint j = i / (d.x * 6), part = (i / 6) % d.x, k = i % 6;
    w[i] = tmp[part * d.y * 6 + j * 6 + k];
  }
}
[[kernel]] void fz_repack_s(device ushort* S [[buffer(0)]], constant uint2& d [[buffer(1)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup ushort tmp[80];
  const uint n = d.x * d.y;
  device ushort* s = S + size_t(row) * n;
  for (uint i = t; i < n; i += 128) tmp[i] = s[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = t; i < n; i += 128) s[i] = tmp[(i % d.x) * d.y + i / d.x];
}
// FZ_PREFETCH: read a weight buffer into the cache while a latency-bound launch runs beside it.
[[kernel]] void fz_touch(const device uint4* w [[buffer(0)]], device uint* sink [[buffer(1)]], constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]], uint gs [[threads_per_grid]]) {
  uint acc = 0;
  for (uint k = i; k < n; k += gs) { const uint4 v = w[k]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x9e3779b9u) sink[0] = acc;
}

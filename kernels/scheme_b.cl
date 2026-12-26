// Scheme B (12-digit SHA-1 trip) OpenCL C kernel — GPU trip search, Phase 2.
//
// Counter -> key mapping is identical to trip_core::keymap
// (src/keymap.rs): charset "0-9A-Za-z" in that order, the counter is a
// base-62 number whose least significant digit is the LAST key char.
//
// SHA-1 is hand-written for a single padded block (FIPS 180-1), which
// covers any key of up to 55 bytes; Phase 2 uses key length 12.
// The trip is the first 12 Base64 chars of the raw 20-byte digest,
// with '+' replaced by '.', '/' kept (test-vectors.md, scheme B).

#define CHARSET_LEN 62u

// Charset order is 0-9, A-Z, a-z (spec section 4.2), computed
// arithmetically to avoid dynamic indexing into a constant array.
static uchar digit_char(ulong d) {
    if (d < 10UL) return (uchar)('0' + d);
    if (d < 36UL) return (uchar)('A' + (d - 10UL));
    return (uchar)('a' + (d - 36UL));
}

static void derive_key(ulong counter, uint key_len, uchar *key) {
    ulong c = counter;
    for (int i = (int)key_len - 1; i >= 0; --i) {
        key[i] = digit_char(c % CHARSET_LEN);
        c /= CHARSET_LEN;
    }
}

// SHA-1 over msg[0..len) (len <= 55), digest written as 20 raw bytes.
static void sha1_single_block(const uchar *msg, uint len, uchar *digest) {
    uint w[80];
    for (uint i = 0; i < 16; i++) {
        uint word = 0;
        for (uint j = 0; j < 4; j++) {
            uint pos = i * 4 + j;
            uchar b;
            if (pos < len) {
                b = msg[pos];
            } else if (pos == len) {
                b = 0x80;
            } else if (pos >= 56) {
                // 64-bit big-endian bit length occupies bytes 56..63.
                uint shift = (63 - pos) * 8;
                b = (uchar)(((ulong)len * 8UL) >> shift);
            } else {
                b = 0;
            }
            word = (word << 8) | (uint)b;
        }
        w[i] = word;
    }
    for (uint i = 16; i < 80; i++) {
        w[i] = rotate(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1u);
    }

    uint a = 0x67452301u, b = 0xEFCDAB89u, c = 0x98BADCFEu;
    uint d = 0x10325476u, e = 0xC3D2E1F0u;
    for (uint i = 0; i < 80; i++) {
        uint f, k;
        if (i < 20)      { f = (b & c) | (~b & d);          k = 0x5A827999u; }
        else if (i < 40) { f = b ^ c ^ d;                   k = 0x6ED9EBA1u; }
        else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
        else             { f = b ^ c ^ d;                   k = 0xCA62C1D6u; }
        uint tmp = rotate(a, 5u) + f + e + k + w[i];
        e = d; d = c; c = rotate(b, 30u); b = a; a = tmp;
    }
    uint h[5];
    h[0] = 0x67452301u + a; h[1] = 0xEFCDAB89u + b; h[2] = 0x98BADCFEu + c;
    h[3] = 0x10325476u + d; h[4] = 0xC3D2E1F0u + e;
    for (uint i = 0; i < 5; i++) {
        digest[i * 4 + 0] = (uchar)(h[i] >> 24);
        digest[i * 4 + 1] = (uchar)(h[i] >> 16);
        digest[i * 4 + 2] = (uchar)(h[i] >> 8);
        digest[i * 4 + 3] = (uchar)(h[i]);
    }
}

static uchar b64_char(uint idx) {
    idx &= 63u;
    if (idx < 26u) return (uchar)('A' + idx);
    if (idx < 52u) return (uchar)('a' + (idx - 26u));
    if (idx < 62u) return (uchar)('0' + (idx - 52u));
    return (idx == 62u) ? (uchar)'+' : (uchar)'/';
}

// First 12 Base64 chars of the digest, '+' -> '.'.
static void trip12(const uchar *digest, uchar *out) {
    for (uint p = 0; p < 12; p++) {
        uint base = (p / 4) * 3;
        uchar b0 = digest[base], b1 = digest[base + 1], b2 = digest[base + 2];
        uint idx;
        switch (p % 4) {
            case 0:  idx = b0 >> 2; break;
            case 1:  idx = ((uint)(b0 & 3) << 4) | (b1 >> 4); break;
            case 2:  idx = ((uint)(b1 & 15) << 2) | (b2 >> 6); break;
            default: idx = b2 & 63; break;
        }
        uchar ch = b64_char(idx);
        out[p] = (ch == '+') ? (uchar)'.' : ch;
    }
}

static void compute_trip(ulong counter, uint key_len, uchar *trip_out) {
    uchar key[55];
    uchar digest[20];
    derive_key(counter, key_len, key);
    sha1_single_block(key, key_len, digest);
    trip12(digest, trip_out);
}

// Search: each work item handles counter = start + global_id.
// A position matches when mask[i] == 0 or trip[i] == expected[i].
// Matching counters are appended to hits[] via the atomic counter in
// hit_count[0]; appends beyond capacity are counted but not stored.
kernel void search_b(global ulong *hits,
                     global uint *hit_count,
                     ulong start,
                     uint key_len,
                     global const uchar *expected,
                     global const uchar *mask,
                     uint capacity) {
    ulong counter = start + (ulong)get_global_id(0);
    uchar trip[12];
    compute_trip(counter, key_len, trip);
    for (uint i = 0; i < 12; i++) {
        if (mask[i] != 0 && trip[i] != expected[i]) {
            return;
        }
    }
    uint slot = atomic_inc(hit_count);
    if (slot < capacity) {
        hits[slot] = counter;
    }
}

// Dump: write the 12-char trip for each counter in counters[] to
// out_trips (n * 12 bytes), for CPU cross-checking.
kernel void dump_b(global const ulong *counters,
                   global uchar *out_trips,
                   uint key_len) {
    size_t gid = get_global_id(0);
    uchar trip[12];
    compute_trip(counters[gid], key_len, trip);
    for (uint i = 0; i < 12; i++) {
        out_trips[gid * 12 + i] = trip[i];
    }
}

// ---------------------------------------------------------------------
// Multi-pattern search (Phase 4a). The pattern list is the compiled
// form of trip_core::pattern: per pattern an anchor code
// (0 substring, 1 prefix, 2 suffix, 3 both), a length, and one
// 64-bit mask per pattern position over the trip alphabet in
// TRIP_ALPHABET order ('.'=bit0, '/'=bit1, '0'-'9'=bits2-11,
// 'A'-'Z'=bits12-37, 'a'-'z'=bits38-63). Masks are flattened
// pattern-major with stride 12 (the trip length). A counter is
// recorded once per matching pattern, together with the pattern
// index in hit_pat[]. The single-pattern kernels above are the
// N=1 special case of this semantics and are unchanged.
// ---------------------------------------------------------------------

static uint alpha_idx(uchar c) {
    if (c == (uchar)'.') return 0u;
    if (c == (uchar)'/') return 1u;
    if (c >= (uchar)'0' && c <= (uchar)'9') return (uint)(c - (uchar)'0') + 2u;
    if (c >= (uchar)'A' && c <= (uchar)'Z') return (uint)(c - (uchar)'A') + 12u;
    return (uint)(c - (uchar)'a') + 38u;
}

static int pattern_matches(const uchar *trip, uint trip_len, uint anchor,
                           uint plen, global const ulong *masks) {
    if (plen > trip_len) return 0;
    uint first_off, last_off;
    switch (anchor) {
        case 1:  first_off = 0; last_off = 0; break;
        case 2:  first_off = trip_len - plen; last_off = first_off; break;
        case 3:
            if (plen != trip_len) return 0;
            first_off = 0; last_off = 0; break;
        default: first_off = 0; last_off = trip_len - plen; break;
    }
    for (uint off = first_off; off <= last_off; off++) {
        int ok = 1;
        for (uint j = 0; j < plen; j++) {
            if (((masks[j] >> alpha_idx(trip[off + j])) & 1UL) == 0UL) {
                ok = 0;
                break;
            }
        }
        if (ok) return 1;
    }
    return 0;
}

kernel void search_b_multi(global ulong *hits,
                           global uint *hit_pat,
                           global uint *hit_count,
                           ulong start,
                           uint key_len,
                           uint pat_count,
                           global const uint *anchors,
                           global const uint *plens,
                           global const ulong *masks,
                           uint capacity) {
    ulong counter = start + (ulong)get_global_id(0);
    uchar trip[12];
    compute_trip(counter, key_len, trip);
    for (uint p = 0; p < pat_count; p++) {
        if (pattern_matches(trip, 12u, anchors[p], plens[p],
                            masks + (size_t)p * 12u)) {
            uint slot = atomic_inc(hit_count);
            if (slot < capacity) {
                hits[slot] = counter;
                hit_pat[slot] = p;
            }
        }
    }
}

// ---------------------------------------------------------------------
// SJIS multi-pattern search (Phase 13). The key space is the
// shape decomposition of trip_core::keyspace (see src/keyspace.rs):
// this kernel handles ONE shape per launch. Positions are given
// by per-position parameter arrays: radix[i] (table size),
// width[i] (1 or 2 bytes per token; 3 = a scheme A lone lead byte,
// unused here), byte_off[i] (byte offset of the token in the key),
// table_off[i] (offset into the concatenated byte table
// singles_first ++ singles ++ pairs flattened ++ leads).
// The local counter is a mixed-radix number whose least
// significant digit is the LAST position. Hits are recorded as
// counter_base + local counter, i.e. global counters.
// ---------------------------------------------------------------------

static void derive_key_sjis(ulong lcount, uint npos,
                            global const uint *radix,
                            global const uchar *width,
                            global const uchar *byte_off,
                            global const uint *table_off,
                            global const uchar *tables,
                            uchar *key) {
    uint digits[16];
    ulong c = lcount;
    for (int i = (int)npos - 1; i >= 0; --i) {
        digits[i] = (uint)(c % (ulong)radix[i]);
        c /= (ulong)radix[i];
    }
    for (uint i = 0; i < npos; i++) {
        uint off = table_off[i] + digits[i] * (uint)width[i];
        key[byte_off[i]] = tables[off];
        if (width[i] == 2u) {
            key[byte_off[i] + 1] = tables[off + 1];
        }
    }
}

kernel void search_b_multi_sjis(global ulong *hits,
                                global uint *hit_pat,
                                global uint *hit_count,
                                ulong local_start,
                                ulong counter_base,
                                uint key_len,
                                uint pat_count,
                                global const uint *anchors,
                                global const uint *plens,
                                global const ulong *masks,
                                uint capacity,
                                global const uchar *tables,
                                global const uint *radix,
                                global const uchar *width,
                                global const uchar *byte_off,
                                global const uint *table_off,
                                uint npos) {
    ulong lcount = local_start + (ulong)get_global_id(0);
    uchar key[55];
    derive_key_sjis(lcount, npos, radix, width, byte_off, table_off, tables, key);
    uchar digest[20];
    sha1_single_block(key, key_len, digest);
    uchar trip[12];
    trip12(digest, trip);
    for (uint p = 0; p < pat_count; p++) {
        if (pattern_matches(trip, 12u, anchors[p], plens[p],
                            masks + (size_t)p * 12u)) {
            uint slot = atomic_inc(hit_count);
            if (slot < capacity) {
                hits[slot] = counter_base + lcount;
                hit_pat[slot] = p;
            }
        }
    }
}

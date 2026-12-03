#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CLS_L 1u
#define CLS_N 2u
#define CLS_S 4u
#define CLS_NFC_SAFE 8u

#define CACHE_CAP (1u << 17)
#define CACHE_MASK (CACHE_CAP - 1u)
#define CACHE_MAX_BYTES (16u << 20)

static inline uint64_t hash_bytes(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

static inline uint64_t hash_pair(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

typedef struct {
    uint64_t key;
    uint32_t rank;
    int32_t merged_id;
} MergeEntry;

typedef struct {
    MergeEntry *entries;
    uint32_t mask;
} MergeTable;

static int merge_table_init(
    MergeTable *mt,
    const int32_t *left,
    const int32_t *right,
    const int32_t *merged,
    int64_t count
) {
    uint64_t cap = 1024;
    while (cap < (uint64_t)(count > 0 ? count : 1) * 2ULL) cap <<= 1;
    if (cap > (1ULL << 30)) return -1;
    mt->entries = (MergeEntry *)malloc((size_t)cap * sizeof(MergeEntry));
    if (!mt->entries) return -1;
    mt->mask = (uint32_t)(cap - 1);
    for (uint64_t i = 0; i < cap; ++i) {
        mt->entries[i].key = UINT64_MAX;
        mt->entries[i].rank = UINT32_MAX;
        mt->entries[i].merged_id = -1;
    }
    for (int64_t i = 0; i < count; ++i) {
        uint64_t k = ((uint64_t)(uint32_t)left[i] << 32) | (uint32_t)right[i];
        uint32_t slot = (uint32_t)hash_pair(k) & mt->mask;
        while (mt->entries[slot].key != UINT64_MAX) {
            if (mt->entries[slot].key == k) break;
            slot = (slot + 1u) & mt->mask;
        }
        if (mt->entries[slot].key == UINT64_MAX) {
            mt->entries[slot].key = k;
            mt->entries[slot].rank = (uint32_t)i;
            mt->entries[slot].merged_id = merged[i];
        }
    }
    return 0;
}

static inline bool merge_lookup(
    const MergeTable *mt,
    int32_t a,
    int32_t b,
    uint32_t *rank_out,
    int32_t *merged_out
) {
    uint64_t k = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t slot = (uint32_t)hash_pair(k) & mt->mask;
    for (;;) {
        uint64_t tk = mt->entries[slot].key;
        if (tk == k) {
            *rank_out = mt->entries[slot].rank;
            *merged_out = mt->entries[slot].merged_id;
            return true;
        }
        if (tk == UINT64_MAX) return false;
        slot = (slot + 1u) & mt->mask;
    }
}

typedef struct {
    int32_t *data;
    size_t len;
    size_t cap;
} I32Vec;

static inline int i32vec_init(I32Vec *v, size_t initial_cap) {
    v->len = 0;
    if (initial_cap == 0) {
        v->cap = 0;
        v->data = NULL;
        return 0;
    }
    v->data = (int32_t *)malloc(initial_cap * sizeof(int32_t));
    if (!v->data) {
        v->cap = 0;
        return -1;
    }
    v->cap = initial_cap;
    return 0;
}

static inline void i32vec_free(I32Vec *v) {
    free(v->data);
    v->data = NULL;
    v->len = 0;
    v->cap = 0;
}

static inline int i32vec_reserve(I32Vec *v, size_t need) {
    if (need <= v->cap) return 0;
    size_t ncap = v->cap ? v->cap : 256;
    while (ncap < need) ncap <<= 1;
    int32_t *nd = (int32_t *)realloc(v->data, ncap * sizeof(int32_t));
    if (!nd) return -1;
    v->data = nd;
    v->cap = ncap;
    return 0;
}

static inline int i32vec_push(I32Vec *v, int32_t x) {
    if (v->len == v->cap && i32vec_reserve(v, v->len + 1) != 0) return -1;
    v->data[v->len++] = x;
    return 0;
}

static inline int i32vec_append(I32Vec *v, const int32_t *src, size_t n) {
    if (n == 0) return 0;
    if (v->len + n > v->cap && i32vec_reserve(v, v->len + n) != 0) return -1;
    memcpy(v->data + v->len, src, n * sizeof(int32_t));
    v->len += n;
    return 0;
}

typedef struct {
    uint64_t hash;
    uint32_t byte_off;
    uint32_t byte_len;
    uint32_t tok_off;
    uint32_t tok_len;
} CacheSlot;

typedef struct {
    CacheSlot *slots;
    uint8_t *byte_pool;
    size_t byte_len;
    size_t byte_cap;
    int32_t *tok_pool;
    size_t tok_len;
    size_t tok_cap;
} WordCache;

static int word_cache_init(WordCache *c) {
    c->slots = (CacheSlot *)calloc(CACHE_CAP, sizeof(CacheSlot));
    c->byte_cap = 1u << 20;
    c->byte_len = 0;
    c->byte_pool = (uint8_t *)malloc(c->byte_cap);
    c->tok_cap = 1u << 18;
    c->tok_len = 0;
    c->tok_pool = (int32_t *)malloc(c->tok_cap * sizeof(int32_t));
    if (!c->slots || !c->byte_pool || !c->tok_pool) {
        free(c->slots);
        free(c->byte_pool);
        free(c->tok_pool);
        memset(c, 0, sizeof(*c));
        return -1;
    }
    return 0;
}

static void word_cache_free(WordCache *c) {
    free(c->slots);
    free(c->byte_pool);
    free(c->tok_pool);
    memset(c, 0, sizeof(*c));
}

static inline bool word_cache_find(const WordCache *c, const uint8_t *p, uint32_t len, uint64_t h, I32Vec *out) {
    const CacheSlot *s = &c->slots[(uint32_t)h & CACHE_MASK];
    if (s->tok_len != 0 && s->hash == h && s->byte_len == len &&
        memcmp(c->byte_pool + s->byte_off, p, len) == 0) {
        return i32vec_append(out, c->tok_pool + s->tok_off, s->tok_len) == 0;
    }
    return false;
}

static inline void word_cache_insert(WordCache *c, const uint8_t *p, uint32_t len, uint64_t h,
                                     const int32_t *toks, uint32_t tlen) {
    if (len == 0 || len > 128 || tlen == 0) return;
    if (c->byte_len + len > CACHE_MAX_BYTES) {
        memset(c->slots, 0, CACHE_CAP * sizeof(CacheSlot));
        c->byte_len = 0;
        c->tok_len = 0;
    }
    if (c->byte_len + len > c->byte_cap) {
        size_t ncap = c->byte_cap << 1;
        while (ncap < c->byte_len + len) ncap <<= 1;
        uint8_t *nb = (uint8_t *)realloc(c->byte_pool, ncap);
        if (!nb) return;
        c->byte_pool = nb;
        c->byte_cap = ncap;
    }
    if (c->tok_len + tlen > c->tok_cap) {
        size_t ncap = c->tok_cap << 1;
        while (ncap < c->tok_len + tlen) ncap <<= 1;
        int32_t *nt = (int32_t *)realloc(c->tok_pool, ncap * sizeof(int32_t));
        if (!nt) return;
        c->tok_pool = nt;
        c->tok_cap = ncap;
    }
    uint32_t boff = (uint32_t)c->byte_len;
    memcpy(c->byte_pool + boff, p, len);
    c->byte_len += len;
    uint32_t toff = (uint32_t)c->tok_len;
    memcpy(c->tok_pool + toff, toks, tlen * sizeof(int32_t));
    c->tok_len += tlen;
    CacheSlot *s = &c->slots[(uint32_t)h & CACHE_MASK];
    s->hash = h;
    s->byte_off = boff;
    s->byte_len = len;
    s->tok_off = toff;
    s->tok_len = tlen;
}

typedef struct {
    uint32_t rank;
    int32_t pos;
    int32_t left_id;
    int32_t right_id;
    int32_t merged_id;
} HeapItem;

static inline bool heap_less(const HeapItem *a, const HeapItem *b) {
    return a->rank != b->rank ? (a->rank < b->rank) : (a->pos < b->pos);
}

typedef struct {
    HeapItem *data;
    size_t len;
    size_t cap;
} MinHeap;

static inline int heap_push(MinHeap *h, HeapItem it) {
    if (h->len == h->cap) {
        size_t ncap = h->cap ? (h->cap << 1) : 128;
        HeapItem *nd = (HeapItem *)realloc(h->data, ncap * sizeof(HeapItem));
        if (!nd) return -1;
        h->data = nd;
        h->cap = ncap;
    }
    size_t i = h->len++;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (!heap_less(&it, &h->data[p])) break;
        h->data[i] = h->data[p];
        i = p;
    }
    h->data[i] = it;
    return 0;
}

static inline HeapItem heap_pop(MinHeap *h) {
    HeapItem top = h->data[0];
    HeapItem last = h->data[--h->len];
    size_t i = 0;
    for (;;) {
        size_t l = (i << 1) + 1;
        if (l >= h->len) break;
        size_t r = l + 1;
        size_t best = (r < h->len && heap_less(&h->data[r], &h->data[l])) ? r : l;
        if (!heap_less(&h->data[best], &last)) break;
        h->data[i] = h->data[best];
        i = best;
    }
    if (h->len > 0) h->data[i] = last;
    return top;
}

typedef struct {
    int32_t byte_to_id[256];
    uint8_t bmp_cls[65536];
    MergeTable merges;
    int32_t max_digit_run;
    int32_t check_nfc;
    uint8_t added_first_mask[256];
    uint8_t *added_bytes;
    int32_t *added_offs;
    int32_t num_added;
} BpeEngine;

static inline bool has_added_token(const BpeEngine *eng, const uint8_t *p, size_t n) {
    if (eng->num_added == 0) return false;
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = p[i];
        if (eng->added_first_mask[b]) {
            for (int32_t t = 0; t < eng->num_added; ++t) {
                int32_t s = eng->added_offs[t];
                int32_t e = eng->added_offs[t + 1];
                size_t tl = (size_t)(e - s);
                if (tl > 0 && eng->added_bytes[s] == b && i + tl <= n &&
                    memcmp(p + i, eng->added_bytes + s, tl) == 0) {
                    return true;
                }
            }
        }
    }
    return false;
}

static inline bool decode_safe_bmp(
    const BpeEngine *eng,
    const uint8_t *p,
    size_t n,
    size_t i,
    uint32_t *cp_out,
    size_t *len_out,
    uint8_t *cls_out
) {
    uint8_t b0 = p[i];
    if (b0 < 0x80) {
        *cp_out = b0;
        *len_out = 1;
        *cls_out = eng->bmp_cls[b0];
        return true;
    }
    uint32_t cp;
    size_t len;
    if ((b0 & 0xE0) == 0xC0) {
        if (i + 1 >= n) return false;
        uint8_t b1 = p[i + 1];
        if ((b1 & 0xC0) != 0x80) return false;
        cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(b1 & 0x3F);
        if (cp < 0x80) return false;
        len = 2;
    } else if ((b0 & 0xF0) == 0xE0) {
        if (i + 2 >= n) return false;
        uint8_t b1 = p[i + 1];
        uint8_t b2 = p[i + 2];
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return false;
        cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(b1 & 0x3F) << 6) | (uint32_t)(b2 & 0x3F);
        if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        len = 3;
    } else {
        return false;
    }
    uint8_t cls = eng->bmp_cls[cp];
    if (eng->check_nfc && !(cls & CLS_NFC_SAFE)) return false;
    *cp_out = cp;
    *len_out = len;
    *cls_out = cls;
    return true;
}

typedef struct {
    int32_t id;
    int32_t prev;
    int32_t next;
} BpeNode;

static int encode_piece_bpe(
    const BpeEngine *eng,
    const uint8_t *p,
    size_t len,
    WordCache *cache,
    I32Vec *out,
    I32Vec *scratch
) {
    if (len == 0) return 0;
    if (len > (size_t)INT32_MAX) return -1;
    if (len == 1) return i32vec_push(out, eng->byte_to_id[p[0]]);

    uint64_t h = hash_bytes(p, len);
    if (word_cache_find(cache, p, (uint32_t)len, h, out)) return 0;

    if (len <= 64) {
        int32_t buf[64];
        for (size_t i = 0; i < len; ++i) buf[i] = eng->byte_to_id[p[i]];
        size_t m = len;
        while (m > 1) {
            uint32_t best_rank = UINT32_MAX;
            int32_t best_id = -1;
            size_t best_pos = 0;
            for (size_t k = 0; k + 1 < m; ++k) {
                uint32_t r;
                int32_t mid;
                if (merge_lookup(&eng->merges, buf[k], buf[k + 1], &r, &mid) && r < best_rank) {
                    best_rank = r;
                    best_id = mid;
                    best_pos = k;
                }
            }
            if (best_rank == UINT32_MAX) break;
            buf[best_pos] = best_id;
            memmove(buf + best_pos + 1, buf + best_pos + 2, (m - best_pos - 2) * sizeof(int32_t));
            --m;
        }
        if (i32vec_append(out, buf, m) != 0) return -1;
        word_cache_insert(cache, p, (uint32_t)len, h, buf, (uint32_t)m);
        return 0;
    }

    BpeNode *nodes = (BpeNode *)malloc(len * sizeof(BpeNode));
    if (!nodes) return -1;
    for (size_t i = 0; i < len; ++i) {
        nodes[i].id = eng->byte_to_id[p[i]];
        nodes[i].prev = (int32_t)i - 1;
        nodes[i].next = (i + 1 < len) ? (int32_t)i + 1 : -1;
    }
    MinHeap pq = {NULL, 0, 0};
    for (size_t i = 0; i + 1 < len; ++i) {
        uint32_t r;
        int32_t mid;
        if (merge_lookup(&eng->merges, nodes[i].id, nodes[i + 1].id, &r, &mid)) {
            HeapItem it = {r, (int32_t)i, nodes[i].id, nodes[i + 1].id, mid};
            if (heap_push(&pq, it) != 0) {
                free(pq.data);
                free(nodes);
                return -1;
            }
        }
    }
    while (pq.len > 0) {
        HeapItem it = heap_pop(&pq);
        int32_t pos = it.pos;
        if (nodes[pos].id != it.left_id) continue;
        int32_t nxt = nodes[pos].next;
        if (nxt < 0 || nodes[nxt].id != it.right_id) continue;
        nodes[pos].id = it.merged_id;
        int32_t nnxt = nodes[nxt].next;
        nodes[pos].next = nnxt;
        nodes[nxt].id = -1;
        if (nnxt >= 0) nodes[nnxt].prev = pos;
        int32_t prv = nodes[pos].prev;
        if (prv >= 0) {
            uint32_t r;
            int32_t mid;
            if (merge_lookup(&eng->merges, nodes[prv].id, nodes[pos].id, &r, &mid)) {
                HeapItem nit = {r, prv, nodes[prv].id, nodes[pos].id, mid};
                if (heap_push(&pq, nit) != 0) {
                    free(pq.data);
                    free(nodes);
                    return -1;
                }
            }
        }
        if (nnxt >= 0) {
            uint32_t r;
            int32_t mid;
            if (merge_lookup(&eng->merges, nodes[pos].id, nodes[nnxt].id, &r, &mid)) {
                HeapItem nit = {r, pos, nodes[pos].id, nodes[nnxt].id, mid};
                if (heap_push(&pq, nit) != 0) {
                    free(pq.data);
                    free(nodes);
                    return -1;
                }
            }
        }
    }
    scratch->len = 0;
    for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
        if (i32vec_push(scratch, nodes[cur].id) != 0) {
            free(pq.data);
            free(nodes);
            return -1;
        }
    }
    free(pq.data);
    free(nodes);
    if (i32vec_append(out, scratch->data, scratch->len) != 0) return -1;
    word_cache_insert(cache, p, (uint32_t)len, h, scratch->data, (uint32_t)scratch->len);
    return 0;
}

static int encode_segment_native(
    const BpeEngine *eng,
    const uint8_t *p,
    size_t n,
    WordCache *cache,
    I32Vec *out,
    I32Vec *scratch
) {
    if (has_added_token(eng, p, n)) return 0;
    size_t saved_out = out->len;
    size_t i = 0;
    while (i < n) {
        uint32_t cp;
        size_t clen;
        uint8_t cls;
        if (!decode_safe_bmp(eng, p, n, i, &cp, &clen, &cls)) {
            out->len = saved_out;
            return 0;
        }
        size_t start = i;

        /* Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
        if (cp == '\'' && i + 1 < n && p[i + 1] < 0x80) {
            uint8_t c1 = p[i + 1] | 0x20u;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                i += 2;
                if (encode_piece_bpe(eng, p + start, i - start, cache, out, scratch) != 0) return -1;
                continue;
            }
            if (i + 2 < n && p[i + 2] < 0x80) {
                uint8_t c2 = p[i + 2] | 0x20u;
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    i += 3;
                    if (encode_piece_bpe(eng, p + start, i - start, cache, out, scratch) != 0) return -1;
                    continue;
                }
            }
        }

        /* Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+ */
        if (cls & CLS_L) {
            i += clen;
            while (i < n) {
                uint32_t cp2;
                size_t l2;
                uint8_t c2;
                if (!decode_safe_bmp(eng, p, n, i, &cp2, &l2, &c2)) {
                    out->len = saved_out;
                    return 0;
                }
                if (!(c2 & CLS_L)) break;
                i += l2;
            }
            if (encode_piece_bpe(eng, p + start, i - start, cache, out, scratch) != 0) return -1;
            continue;
        }
        if (cp != '\r' && cp != '\n' && !(cls & CLS_N) && i + clen < n) {
            uint32_t cp2;
            size_t l2;
            uint8_t c2;
            if (!decode_safe_bmp(eng, p, n, i + clen, &cp2, &l2, &c2)) {
                out->len = saved_out;
                return 0;
            }
            if (c2 & CLS_L) {
                i += clen + l2;
                while (i < n) {
                    uint32_t cp3;
                    size_t l3;
                    uint8_t c3;
                    if (!decode_safe_bmp(eng, p, n, i, &cp3, &l3, &c3)) {
                        out->len = saved_out;
                        return 0;
                    }
                    if (!(c3 & CLS_L)) break;
                    i += l3;
                }
                if (encode_piece_bpe(eng, p + start, i - start, cache, out, scratch) != 0) return -1;
                continue;
            }
        }

        /* Branch 3: \p{N}{1,max_digit_run} */
        if (cls & CLS_N) {
            i += clen;
            int32_t count = 1;
            while (count < eng->max_digit_run && i < n) {
                uint32_t cp2;
                size_t l2;
                uint8_t c2;
                if (!decode_safe_bmp(eng, p, n, i, &cp2, &l2, &c2)) {
                    out->len = saved_out;
                    return 0;
                }
                if (!(c2 & CLS_N)) break;
                i += l2;
                ++count;
            }
            if (encode_piece_bpe(eng, p + start, i - start, cache, out, scratch) != 0) return -1;
            continue;
        }

        /* Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]* */
        bool b4_match = false;
        size_t b4_pos = i;
        if (cp == ' ' && i + 1 < n) {
            uint32_t cp2;
            size_t l2;
            uint8_t c2;
            if (!decode_safe_bmp(eng, p, n, i + 1, &cp2, &l2, &c2)) {
                out->len = saved_out;
                return 0;
            }
            if (!(c2 & (CLS_S | CLS_L | CLS_N))) {
                b4_match = true;
                b4_pos = i + 1 + l2;
            }
        } else if (!(cls & (CLS_S | CLS_L | CLS_N))) {
            b4_match = true;
            b4_pos = i + clen;
        }
        if (b4_match) {
            i = b4_pos;
            while (i < n) {
                uint32_t cp2;
                size_t l2;
                uint8_t c2;
                if (!decode_safe_bmp(eng, p, n, i, &cp2, &l2, &c2)) {
                    out->len = saved_out;
                    return 0;
                }
                if (c2 & (CLS_S | CLS_L | CLS_N)) break;
                i += l2;
            }
            while (i < n && (p[i] == '\r' || p[i] == '\n')) ++i;
            if (encode_piece_bpe(eng, p + start, i - start, cache, out, scratch) != 0) return -1;
            continue;
        }

        /* Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+ */
        if (cls & CLS_S) {
            size_t cur = i;
            size_t last_rn_end = 0;
            size_t prev_ws_start = i;
            size_t ws_count = 0;
            while (cur < n) {
                uint32_t cp2;
                size_t l2;
                uint8_t c2;
                if (!decode_safe_bmp(eng, p, n, cur, &cp2, &l2, &c2)) {
                    out->len = saved_out;
                    return 0;
                }
                if (!(c2 & CLS_S)) break;
                prev_ws_start = cur;
                cur += l2;
                ++ws_count;
                if (cp2 == '\r' || cp2 == '\n') last_rn_end = cur;
            }
            if (last_rn_end > 0) {
                i = last_rn_end;
            } else if (cur == n) {
                i = cur;
            } else if (ws_count >= 2) {
                i = prev_ws_start;
            } else {
                i = cur;
            }
            if (encode_piece_bpe(eng, p + start, i - start, cache, out, scratch) != 0) return -1;
            continue;
        }

        out->len = saved_out;
        return 0;
    }
    return 1;
}

typedef struct {
    I32Vec ids;
    int32_t *row_lens;
    int64_t row_count;
    I32Vec fallbacks;
} EncodeChunk;

typedef struct {
    const BpeEngine *eng;
    const uint8_t *data;
    const void *offsets_ptr;
    int32_t offset_is_64;
    const uint8_t *null_bitmap;
    int64_t null_bitmap_offset;
    int64_t num_rows;
    int32_t eos_id;
    int32_t max_length;
    int64_t chunk_size;
    int64_t num_chunks;
    EncodeChunk *chunks;
    atomic_int_fast64_t next_chunk;
    atomic_int failed;
} EncodeCtx;

static inline int64_t get_str_offset(const EncodeCtx *ctx, int64_t idx) {
    if (ctx->offset_is_64) return ((const int64_t *)ctx->offsets_ptr)[idx];
    return (int64_t)((const int32_t *)ctx->offsets_ptr)[idx];
}

static inline bool is_row_valid(const EncodeCtx *ctx, int64_t idx) {
    if (!ctx->null_bitmap) return true;
    int64_t bit = idx + ctx->null_bitmap_offset;
    return ((ctx->null_bitmap[bit >> 3] >> (bit & 7)) & 1u) != 0;
}

static void *encode_worker(void *arg) {
    EncodeCtx *ctx = (EncodeCtx *)arg;
    WordCache cache;
    if (word_cache_init(&cache) != 0) {
        atomic_store(&ctx->failed, 1);
        return NULL;
    }
    I32Vec scratch, row_buf;
    if (i32vec_init(&scratch, 256) != 0 || i32vec_init(&row_buf, 2048) != 0) {
        i32vec_free(&scratch);
        i32vec_free(&row_buf);
        word_cache_free(&cache);
        atomic_store(&ctx->failed, 1);
        return NULL;
    }

    for (;;) {
        if (atomic_load_explicit(&ctx->failed, memory_order_relaxed)) break;
        int64_t c = atomic_fetch_add_explicit(&ctx->next_chunk, 1, memory_order_relaxed);
        if (c >= ctx->num_chunks) break;
        int64_t r0 = c * ctx->chunk_size;
        int64_t r1 = r0 + ctx->chunk_size;
        if (r1 > ctx->num_rows) r1 = ctx->num_rows;
        int64_t cnt = r1 - r0;
        EncodeChunk *co = &ctx->chunks[c];
        co->row_count = cnt;
        co->row_lens = (int32_t *)calloc((size_t)cnt, sizeof(int32_t));
        if (!co->row_lens || i32vec_init(&co->ids, (size_t)cnt * 512) != 0 || i32vec_init(&co->fallbacks, 16) != 0) {
            atomic_store(&ctx->failed, 1);
            break;
        }
        for (int64_t r = r0; r < r1; ++r) {
            if (!is_row_valid(ctx, r)) continue;
            int64_t s = get_str_offset(ctx, r);
            int64_t e = get_str_offset(ctx, r + 1);
            if (e <= s) continue;
            if ((uint64_t)(e - s) > (uint64_t)INT32_MAX) {
                if (i32vec_push(&co->fallbacks, (int32_t)r) != 0) {
                    atomic_store(&ctx->failed, 1);
                    break;
                }
                co->row_lens[r - r0] = -1;
                continue;
            }
            row_buf.len = 0;
            int rc = encode_segment_native(ctx->eng, ctx->data + s, (size_t)(e - s), &cache, &row_buf, &scratch);
            if (rc < 0) {
                atomic_store(&ctx->failed, 1);
                break;
            }
            if (rc == 0) {
                if (i32vec_push(&co->fallbacks, (int32_t)r) != 0) {
                    atomic_store(&ctx->failed, 1);
                    break;
                }
                co->row_lens[r - r0] = -1;
                continue;
            }
            if (ctx->max_length >= 0) {
                int32_t cap = (ctx->eos_id >= 0) ? (ctx->max_length - 1) : ctx->max_length;
                if (cap < 0) cap = 0;
                if ((int64_t)row_buf.len > (int64_t)cap) row_buf.len = (size_t)cap;
            }
            if (ctx->eos_id >= 0) {
                if (i32vec_push(&row_buf, ctx->eos_id) != 0) {
                    atomic_store(&ctx->failed, 1);
                    break;
                }
            }
            if (row_buf.len > (size_t)INT32_MAX) {
                atomic_store(&ctx->failed, 1);
                break;
            }
            co->row_lens[r - r0] = (int32_t)row_buf.len;
            if (i32vec_append(&co->ids, row_buf.data, row_buf.len) != 0) {
                atomic_store(&ctx->failed, 1);
                break;
            }
        }
    }

    i32vec_free(&row_buf);
    i32vec_free(&scratch);
    word_cache_free(&cache);
    return NULL;
}

typedef struct {
    EncodeChunk *chunks;
    int64_t num_chunks;
    const int64_t *chunk_id_bases;
    int32_t *dst_ids;
    atomic_int_fast64_t next_chunk;
} CopyCtx;

static void *copy_chunks_worker(void *arg) {
    CopyCtx *ctx = (CopyCtx *)arg;
    for (;;) {
        int64_t c = atomic_fetch_add_explicit(&ctx->next_chunk, 1, memory_order_relaxed);
        if (c >= ctx->num_chunks) break;
        if (ctx->chunks[c].ids.len > 0) {
            memcpy(ctx->dst_ids + ctx->chunk_id_bases[c], ctx->chunks[c].ids.data,
                   ctx->chunks[c].ids.len * sizeof(int32_t));
        }
    }
    return NULL;
}

typedef struct {
    int32_t *ids;
    int64_t num_ids;
    int64_t *id_offs;
    int64_t num_rows;
    int32_t *seq_lens;
    int64_t num_seq_lens;
    int64_t *sl_offs;
    int32_t *fallback_indices;
    int64_t num_fallbacks;
} BatchResult;

void *bpe_create(
    const int32_t *byte_to_id,
    const uint8_t *bmp_cls,
    const int32_t *merge_left,
    const int32_t *merge_right,
    const int32_t *merge_out,
    int64_t num_merges,
    int32_t max_digit_run,
    int32_t check_nfc,
    const uint8_t *added_bytes,
    const int32_t *added_offs,
    int32_t num_added
) {
    BpeEngine *eng = (BpeEngine *)calloc(1, sizeof(BpeEngine));
    if (!eng) return NULL;
    memcpy(eng->byte_to_id, byte_to_id, 256 * sizeof(int32_t));
    memcpy(eng->bmp_cls, bmp_cls, 65536);
    if (merge_table_init(&eng->merges, merge_left, merge_right, merge_out, num_merges) != 0) {
        free(eng);
        return NULL;
    }
    eng->max_digit_run = max_digit_run;
    eng->check_nfc = check_nfc;
    eng->num_added = num_added;
    if (num_added > 0) {
        int32_t total_b = added_offs[num_added];
        eng->added_offs = (int32_t *)malloc((size_t)(num_added + 1) * sizeof(int32_t));
        eng->added_bytes = (uint8_t *)malloc((size_t)(total_b > 0 ? total_b : 1));
        if (!eng->added_offs || !eng->added_bytes) {
            free(eng->merges.entries);
            free(eng->added_offs);
            free(eng->added_bytes);
            free(eng);
            return NULL;
        }
        memcpy(eng->added_offs, added_offs, (size_t)(num_added + 1) * sizeof(int32_t));
        if (total_b > 0) memcpy(eng->added_bytes, added_bytes, (size_t)total_b);
        for (int32_t i = 0; i < num_added; ++i) {
            if (added_offs[i + 1] > added_offs[i]) {
                eng->added_first_mask[added_bytes[added_offs[i]]] = 1;
            }
        }
    }
    return eng;
}

void bpe_destroy(void *ptr) {
    BpeEngine *eng = (BpeEngine *)ptr;
    if (!eng) return;
    free(eng->merges.entries);
    free(eng->added_bytes);
    free(eng->added_offs);
    free(eng);
}

void bpe_free_result(BatchResult *r) {
    if (!r) return;
    free(r->ids);
    free(r->id_offs);
    free(r->seq_lens);
    free(r->sl_offs);
    free(r->fallback_indices);
    free(r);
}

BatchResult *bpe_encode_batch(
    void *eng_ptr,
    const uint8_t *data,
    const void *offsets_ptr,
    int32_t offset_is_64,
    const uint8_t *null_bitmap,
    int64_t null_bitmap_offset,
    int64_t num_rows,
    int32_t eos_id,
    int32_t max_length,
    int32_t num_threads
) {
    if (num_rows < 0 || num_rows > (int64_t)INT32_MAX) return NULL;
    if (num_rows == 0) {
        BatchResult *r = (BatchResult *)calloc(1, sizeof(BatchResult));
        if (!r) return NULL;
        r->id_offs = (int64_t *)calloc(1, sizeof(int64_t));
        if (!r->id_offs) {
            free(r);
            return NULL;
        }
        return r;
    }

    int64_t chunk_size = 512;
    int64_t num_chunks = (num_rows + chunk_size - 1) / chunk_size;
    int32_t nt = num_threads > 1 ? num_threads : 1;
    if ((int64_t)nt > num_chunks) nt = (int32_t)num_chunks;

    EncodeCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.eng = (const BpeEngine *)eng_ptr;
    ctx.data = data;
    ctx.offsets_ptr = offsets_ptr;
    ctx.offset_is_64 = offset_is_64;
    ctx.null_bitmap = null_bitmap;
    ctx.null_bitmap_offset = null_bitmap_offset;
    ctx.num_rows = num_rows;
    ctx.eos_id = eos_id;
    ctx.max_length = max_length;
    ctx.chunk_size = chunk_size;
    ctx.num_chunks = num_chunks;
    ctx.chunks = (EncodeChunk *)calloc((size_t)num_chunks, sizeof(EncodeChunk));
    atomic_init(&ctx.next_chunk, 0);
    atomic_init(&ctx.failed, 0);
    if (!ctx.chunks) return NULL;

    pthread_t *threads = (nt > 1) ? (pthread_t *)malloc((size_t)(nt - 1) * sizeof(pthread_t)) : NULL;
    int32_t spawned = 0;
    if (threads) {
        for (int32_t t = 1; t < nt; ++t) {
            if (pthread_create(&threads[spawned], NULL, encode_worker, &ctx) == 0) ++spawned;
        }
    }
    encode_worker(&ctx);
    for (int32_t t = 0; t < spawned; ++t) pthread_join(threads[t], NULL);

    BatchResult *res = NULL;
    int64_t *chunk_bases = NULL;
    if (!atomic_load(&ctx.failed)) {
        chunk_bases = (int64_t *)malloc((size_t)(num_chunks + 1) * sizeof(int64_t));
        int64_t total_ids = 0, total_fb = 0;
        if (chunk_bases) {
            for (int64_t c = 0; c < num_chunks; ++c) {
                chunk_bases[c] = total_ids;
                total_ids += (int64_t)ctx.chunks[c].ids.len;
                total_fb += (int64_t)ctx.chunks[c].fallbacks.len;
            }
            chunk_bases[num_chunks] = total_ids;
        }
        res = (BatchResult *)calloc(1, sizeof(BatchResult));
        if (res && chunk_bases) {
            res->num_ids = total_ids;
            res->num_rows = num_rows;
            res->num_fallbacks = total_fb;
            res->ids = (int32_t *)malloc((size_t)(total_ids > 0 ? total_ids : 1) * sizeof(int32_t));
            res->id_offs = (int64_t *)malloc((size_t)(num_rows + 1) * sizeof(int64_t));
            res->fallback_indices = (int32_t *)malloc((size_t)(total_fb > 0 ? total_fb : 1) * sizeof(int32_t));
            if (res->ids && res->id_offs && res->fallback_indices) {
                /* Parallel memcpy of chunks into contiguous output ids */
                if (total_ids > 0) {
                    CopyCtx cctx = {ctx.chunks, num_chunks, chunk_bases, res->ids, 0};
                    atomic_init(&cctx.next_chunk, 0);
                    int32_t cspawned = 0;
                    if (threads) {
                        for (int32_t t = 1; t < nt; ++t) {
                            if (pthread_create(&threads[cspawned], NULL, copy_chunks_worker, &cctx) == 0) ++cspawned;
                        }
                    }
                    copy_chunks_worker(&cctx);
                    for (int32_t t = 0; t < cspawned; ++t) pthread_join(threads[t], NULL);
                }
                int64_t row_pos = 0, fb_pos = 0;
                res->id_offs[0] = 0;
                for (int64_t c = 0; c < num_chunks; ++c) {
                    EncodeChunk *co = &ctx.chunks[c];
                    if (co->fallbacks.len > 0) {
                        memcpy(res->fallback_indices + fb_pos, co->fallbacks.data,
                               co->fallbacks.len * sizeof(int32_t));
                        fb_pos += (int64_t)co->fallbacks.len;
                    }
                    for (int64_t j = 0; j < co->row_count; ++j) {
                        int32_t rl = co->row_lens[j];
                        res->id_offs[row_pos + 1] = res->id_offs[row_pos] + (rl > 0 ? rl : 0);
                        ++row_pos;
                    }
                }
            } else {
                bpe_free_result(res);
                res = NULL;
            }
        } else {
            bpe_free_result(res);
            res = NULL;
        }
    }

    free(chunk_bases);
    free(threads);
    for (int64_t c = 0; c < num_chunks; ++c) {
        i32vec_free(&ctx.chunks[c].ids);
        i32vec_free(&ctx.chunks[c].fallbacks);
        free(ctx.chunks[c].row_lens);
    }
    free(ctx.chunks);
    return res;
}

/* Parallel splice of native ids/offs + fallback flat ids/offs into preallocated output buffer. */
typedef struct {
    const int32_t *nat_ids;
    const int64_t *nat_offs;
    const int32_t *fb_ids;
    const int64_t *fb_offs;
    const int32_t *fb_indices;
    int64_t num_fb;
    const int64_t *new_offs;
    int64_t num_rows;
    int32_t *dst_ids;
    int32_t num_threads;
} SpliceCtx;

typedef struct {
    const SpliceCtx *ctx;
    int32_t tid;
} SpliceArg;

static void *splice_worker(void *arg) {
    SpliceArg *sa = (SpliceArg *)arg;
    const SpliceCtx *ctx = sa->ctx;
    int64_t total_spans = ctx->num_fb + 1;
    int64_t s0 = (total_spans * sa->tid) / ctx->num_threads;
    int64_t s1 = (total_spans * (sa->tid + 1)) / ctx->num_threads;
    for (int64_t k = s0; k < s1; ++k) {
        int64_t r_start = (k == 0) ? 0 : ((int64_t)ctx->fb_indices[k - 1] + 1);
        int64_t r_end = (k < ctx->num_fb) ? (int64_t)ctx->fb_indices[k] : ctx->num_rows;
        if (r_end > r_start) {
            int64_t old_s = ctx->nat_offs[r_start];
            int64_t old_e = ctx->nat_offs[r_end];
            if (old_e > old_s) {
                memcpy(ctx->dst_ids + ctx->new_offs[r_start], ctx->nat_ids + old_s,
                       (size_t)(old_e - old_s) * sizeof(int32_t));
            }
        }
        if (k < ctx->num_fb) {
            int64_t fr = (int64_t)ctx->fb_indices[k];
            int64_t fs = ctx->fb_offs[k];
            int64_t fe = ctx->fb_offs[k + 1];
            if (fe > fs) {
                memcpy(ctx->dst_ids + ctx->new_offs[fr], ctx->fb_ids + fs,
                       (size_t)(fe - fs) * sizeof(int32_t));
            }
        }
    }
    return NULL;
}

void bpe_splice_parallel(
    const int32_t *nat_ids,
    const int64_t *nat_offs,
    const int32_t *fb_ids,
    const int64_t *fb_offs,
    const int32_t *fb_indices,
    int64_t num_fb,
    const int64_t *new_offs,
    int64_t num_rows,
    int32_t *dst_ids,
    int32_t num_threads
) {
    int32_t nt = num_threads > 1 ? num_threads : 1;
    if ((int64_t)nt > num_fb + 1) nt = (int32_t)(num_fb + 1);
    SpliceCtx ctx = {nat_ids, nat_offs, fb_ids, fb_offs, fb_indices, num_fb, new_offs, num_rows, dst_ids, nt};
    pthread_t *threads = (nt > 1) ? (pthread_t *)malloc((size_t)(nt - 1) * sizeof(pthread_t)) : NULL;
    SpliceArg *args = (nt > 1 && threads) ? (SpliceArg *)malloc((size_t)nt * sizeof(SpliceArg)) : NULL;
    if (nt <= 1 || !threads || !args) {
        free(threads);
        free(args);
        ctx.num_threads = 1;
        SpliceArg single = {&ctx, 0};
        splice_worker(&single);
        return;
    }
    for (int32_t t = 0; t < nt; ++t) {
        args[t].ctx = &ctx;
        args[t].tid = t;
    }
    int32_t spawned = 0;
    for (int32_t t = 1; t < nt; ++t) {
        if (pthread_create(&threads[spawned], NULL, splice_worker, &args[t]) == 0) ++spawned;
        else splice_worker(&args[t]);
    }
    splice_worker(&args[0]);
    for (int32_t t = 0; t < spawned; ++t) pthread_join(threads[t], NULL);
    free(threads);
    free(args);
}

/* Parallel memset(dst, val, nbytes) to eliminate single-threaded page-fault cost on large buffers. */
typedef struct {
    uint8_t *dst;
    int64_t nbytes;
    int32_t val;
    int32_t nt;
    int32_t tid;
} FillArg;

static void *fill_worker(void *arg) {
    FillArg *fa = (FillArg *)arg;
    int64_t s = (fa->nbytes * fa->tid) / fa->nt;
    int64_t e = (fa->nbytes * (fa->tid + 1)) / fa->nt;
    if (e > s) memset(fa->dst + s, fa->val, (size_t)(e - s));
    return NULL;
}

void bpe_parallel_fill_u8(uint8_t *dst, int64_t nbytes, int32_t val, int32_t num_threads) {
    if (nbytes <= 0) return;
    int32_t nt = num_threads > 1 ? num_threads : 1;
    if (nbytes < (1 << 20)) nt = 1;
    if (nt == 1) {
        memset(dst, val, (size_t)nbytes);
        return;
    }
    pthread_t *threads = (pthread_t *)malloc((size_t)(nt - 1) * sizeof(pthread_t));
    FillArg *args = (FillArg *)malloc((size_t)nt * sizeof(FillArg));
    if (!threads || !args) {
        free(threads);
        free(args);
        memset(dst, val, (size_t)nbytes);
        return;
    }
    for (int32_t t = 0; t < nt; ++t) {
        args[t].dst = dst;
        args[t].nbytes = nbytes;
        args[t].val = val;
        args[t].nt = nt;
        args[t].tid = t;
    }
    int32_t spawned = 0;
    for (int32_t t = 1; t < nt; ++t) {
        if (pthread_create(&threads[spawned], NULL, fill_worker, &args[t]) == 0) ++spawned;
        else fill_worker(&args[t]);
    }
    fill_worker(&args[0]);
    for (int32_t t = 0; t < spawned; ++t) pthread_join(threads[t], NULL);
    free(threads);
    free(args);
}

/* Zero-allocation exact TRL _pack_bfd on one chunk using counting sort + intrusive FIFO linked lists. */
typedef struct {
    int64_t start;
    int32_t len;
} Frag;

typedef struct {
    I32Vec ids;
    int64_t *id_offs;
    int64_t num_bins;
    I32Vec seq_lens;
    int64_t *sl_offs;
} PackChunkOut;

static int pack_bfd_chunk_c(
    const int32_t *all_ids,
    const int64_t *doc_offs,
    int32_t num_docs,
    int32_t seq_length,
    int32_t overflow_mode,
    PackChunkOut *po
) {
    if (seq_length <= 0 || seq_length > (INT32_MAX - 64)) return -1;
    /* Count fragments first */
    size_t nfrags = 0;
    int64_t total_toks = 0;
    for (int32_t d = 0; d < num_docs; ++d) {
        int64_t len = doc_offs[d + 1] - doc_offs[d];
        if (len <= 0) continue;
        if (overflow_mode == 0) {
            ++nfrags;
            total_toks += (len < seq_length ? len : seq_length);
        } else {
            int64_t pieces = (len + (int64_t)seq_length - 1) / (int64_t)seq_length;
            if (pieces > (int64_t)INT32_MAX - (int64_t)nfrags) return -1;
            nfrags += (size_t)pieces;
            total_toks += len;
        }
    }
    if (nfrags > (size_t)INT32_MAX) return -1;
    if (nfrags == 0) {
        po->num_bins = 0;
        return 0;
    }

    Frag *frags = (Frag *)malloc(nfrags * sizeof(Frag));
    int32_t *order = (int32_t *)malloc(nfrags * sizeof(int32_t));
    int32_t *counts = (int32_t *)calloc((size_t)(seq_length + 1), sizeof(int32_t));
    int32_t *head = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t *tail = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t *next_bin = (int32_t *)malloc(nfrags * sizeof(int32_t));
    int32_t *bin_head = (int32_t *)malloc(nfrags * sizeof(int32_t));
    int32_t *bin_tail = (int32_t *)malloc(nfrags * sizeof(int32_t));
    int32_t *next_frag = (int32_t *)malloc(nfrags * sizeof(int32_t));
    int32_t nwords = (seq_length + 64) / 64;
    uint64_t *active = (uint64_t *)calloc((size_t)nwords, sizeof(uint64_t));

    if (!frags || !order || !counts || !head || !tail || !next_bin || !bin_head || !bin_tail || !next_frag || !active) {
        free(frags); free(order); free(counts); free(head); free(tail);
        free(next_bin); free(bin_head); free(bin_tail); free(next_frag); free(active);
        return -1;
    }

    size_t fi = 0;
    for (int32_t d = 0; d < num_docs; ++d) {
        int64_t s = doc_offs[d];
        int64_t len = doc_offs[d + 1] - s;
        if (len <= 0) continue;
        if (overflow_mode == 0) {
            int32_t l = (int32_t)(len < seq_length ? len : seq_length);
            frags[fi].start = s;
            frags[fi].len = l;
            ++counts[l];
            ++fi;
        } else {
            for (int64_t off = 0; off < len; off += seq_length) {
                int32_t l = (int32_t)(len - off < seq_length ? (len - off) : seq_length);
                frags[fi].start = s + off;
                frags[fi].len = l;
                ++counts[l];
                ++fi;
            }
        }
    }

    /* Stable counting sort descending by length (ties preserve ascending fragment index) */
    int32_t pos = 0;
    for (int32_t l = seq_length; l >= 1; --l) {
        int32_t c = counts[l];
        counts[l] = pos;
        pos += c;
    }
    for (size_t i = 0; i < nfrags; ++i) {
        order[counts[frags[i].len]++] = (int32_t)i;
    }

    memset(head, -1, (size_t)(seq_length + 1) * sizeof(int32_t));
    memset(tail, -1, (size_t)(seq_length + 1) * sizeof(int32_t));
    active[seq_length >> 6] |= (1ULL << (seq_length & 63));
    int32_t num_bins = 0;

    for (size_t k = 0; k < nfrags; ++k) {
        int32_t oi = order[k];
        int32_t len = frags[oi].len;
        /* Find smallest active space >= len */
        int32_t w = len >> 6;
        uint64_t m = active[w] & (~0ULL << (len & 63));
        int32_t space = seq_length;
        if (m) {
            space = (w << 6) + __builtin_ctzll(m);
        } else {
            for (++w; w < nwords; ++w) {
                if (active[w]) {
                    space = (w << 6) + __builtin_ctzll(active[w]);
                    break;
                }
            }
        }

        int32_t bidx;
        if (space < seq_length) {
            bidx = head[space];
            int32_t nb = next_bin[bidx];
            head[space] = nb;
            if (nb < 0) {
                tail[space] = -1;
                active[space >> 6] &= ~(1ULL << (space & 63));
            }
            next_frag[bin_tail[bidx]] = oi;
            bin_tail[bidx] = oi;
            next_frag[oi] = -1;
        } else {
            bidx = num_bins++;
            bin_head[bidx] = oi;
            bin_tail[bidx] = oi;
            next_frag[oi] = -1;
        }

        int32_t rem = space - len;
        if (rem > 0) {
            next_bin[bidx] = -1;
            if (head[rem] < 0) {
                head[rem] = bidx;
                tail[rem] = bidx;
                active[rem >> 6] |= (1ULL << (rem & 63));
            } else {
                next_bin[tail[rem]] = bidx;
                tail[rem] = bidx;
            }
        }
    }

    int rc = 0;
    if (i32vec_init(&po->ids, (size_t)total_toks) != 0 || i32vec_init(&po->seq_lens, nfrags) != 0) {
        rc = -1;
    } else {
        po->id_offs = (int64_t *)malloc((size_t)(num_bins + 1) * sizeof(int64_t));
        po->sl_offs = (int64_t *)malloc((size_t)(num_bins + 1) * sizeof(int64_t));
        po->num_bins = num_bins;
    }

    if (rc != 0 || !po->id_offs || !po->sl_offs) {
        rc = -1;
    } else {
        po->id_offs[0] = 0;
        po->sl_offs[0] = 0;
        for (int32_t b = 0; b < num_bins; ++b) {
            for (int32_t cur = bin_head[b]; cur >= 0; cur = next_frag[cur]) {
                const Frag *f = &frags[cur];
                memcpy(po->ids.data + po->ids.len, all_ids + f->start, (size_t)f->len * sizeof(int32_t));
                po->ids.len += (size_t)f->len;
                po->seq_lens.data[po->seq_lens.len++] = f->len;
            }
            po->id_offs[b + 1] = (int64_t)po->ids.len;
            po->sl_offs[b + 1] = (int64_t)po->seq_lens.len;
        }
    }

    free(frags); free(order); free(counts); free(head); free(tail);
    free(next_bin); free(bin_head); free(bin_tail); free(next_frag); free(active);
    return rc;
}

typedef struct {
    const int32_t *ids;
    const int64_t *id_offs;
    int64_t num_docs;
    int32_t pack_batch_rows;
    int32_t seq_length;
    int32_t overflow_mode;
    int64_t num_chunks;
    PackChunkOut *outs;
    atomic_int_fast64_t next_c;
    atomic_int failed;
} PackCtx;

static void *pack_worker(void *arg) {
    PackCtx *ctx = (PackCtx *)arg;
    for (;;) {
        if (atomic_load_explicit(&ctx->failed, memory_order_relaxed)) break;
        int64_t c = atomic_fetch_add_explicit(&ctx->next_c, 1, memory_order_relaxed);
        if (c >= ctx->num_chunks) break;
        int64_t d0 = c * ctx->pack_batch_rows;
        int64_t rem = ctx->num_docs - d0;
        int32_t cnt = (int32_t)(rem < ctx->pack_batch_rows ? rem : ctx->pack_batch_rows);
        if (pack_bfd_chunk_c(ctx->ids, ctx->id_offs + d0, cnt, ctx->seq_length, ctx->overflow_mode, &ctx->outs[c]) != 0) {
            atomic_store(&ctx->failed, 1);
            break;
        }
    }
    return NULL;
}

typedef struct {
    PackChunkOut *outs;
    int64_t num_chunks;
    const int64_t *id_bases;
    const int64_t *sl_bases;
    const int64_t *row_bases;
    int32_t *dst_ids;
    int32_t *dst_sls;
    int64_t *dst_id_offs;
    int64_t *dst_sl_offs;
    atomic_int_fast64_t next_c;
} PackCopyCtx;

static void *pack_copy_worker(void *arg) {
    PackCopyCtx *ctx = (PackCopyCtx *)arg;
    for (;;) {
        int64_t c = atomic_fetch_add_explicit(&ctx->next_c, 1, memory_order_relaxed);
        if (c >= ctx->num_chunks) break;
        PackChunkOut *po = &ctx->outs[c];
        int64_t ib = ctx->id_bases[c];
        int64_t sb = ctx->sl_bases[c];
        int64_t rb = ctx->row_bases[c];
        if (po->ids.len > 0) memcpy(ctx->dst_ids + ib, po->ids.data, po->ids.len * sizeof(int32_t));
        if (po->seq_lens.len > 0) memcpy(ctx->dst_sls + sb, po->seq_lens.data, po->seq_lens.len * sizeof(int32_t));
        for (int64_t i = 0; i < po->num_bins; ++i) {
            ctx->dst_id_offs[rb + i + 1] = ib + po->id_offs[i + 1];
            ctx->dst_sl_offs[rb + i + 1] = sb + po->sl_offs[i + 1];
        }
    }
    return NULL;
}

BatchResult *bpe_pack_bfd_chunks(
    const int32_t *ids,
    const int64_t *id_offs,
    int64_t num_docs,
    int32_t pack_batch_rows,
    int32_t seq_length,
    int32_t overflow_mode,
    int32_t num_threads
) {
    if (num_docs <= 0 || pack_batch_rows <= 0 || seq_length <= 0 || seq_length > (INT32_MAX - 64)) return NULL;
    int64_t num_chunks = (num_docs + pack_batch_rows - 1) / pack_batch_rows;
    int32_t nt = num_threads > 1 ? num_threads : 1;
    if ((int64_t)nt > num_chunks) nt = (int32_t)num_chunks;

    PackCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.ids = ids;
    ctx.id_offs = id_offs;
    ctx.num_docs = num_docs;
    ctx.pack_batch_rows = pack_batch_rows;
    ctx.seq_length = seq_length;
    ctx.overflow_mode = overflow_mode;
    ctx.num_chunks = num_chunks;
    ctx.outs = (PackChunkOut *)calloc((size_t)num_chunks, sizeof(PackChunkOut));
    atomic_init(&ctx.next_c, 0);
    atomic_init(&ctx.failed, 0);
    if (!ctx.outs) return NULL;

    pthread_t *threads = (nt > 1) ? (pthread_t *)malloc((size_t)(nt - 1) * sizeof(pthread_t)) : NULL;
    int32_t spawned = 0;
    if (threads) {
        for (int32_t t = 1; t < nt; ++t) {
            if (pthread_create(&threads[spawned], NULL, pack_worker, &ctx) == 0) ++spawned;
        }
    }
    pack_worker(&ctx);
    for (int32_t t = 0; t < spawned; ++t) pthread_join(threads[t], NULL);

    BatchResult *res = NULL;
    int64_t *id_bases = NULL, *sl_bases = NULL, *row_bases = NULL;
    if (!atomic_load(&ctx.failed)) {
        id_bases = (int64_t *)malloc((size_t)(num_chunks + 1) * sizeof(int64_t));
        sl_bases = (int64_t *)malloc((size_t)(num_chunks + 1) * sizeof(int64_t));
        row_bases = (int64_t *)malloc((size_t)(num_chunks + 1) * sizeof(int64_t));
        res = (BatchResult *)calloc(1, sizeof(BatchResult));
        if (id_bases && sl_bases && row_bases && res) {
            int64_t tids = 0, tsls = 0, trows = 0;
            for (int64_t c = 0; c < num_chunks; ++c) {
                id_bases[c] = tids;
                sl_bases[c] = tsls;
                row_bases[c] = trows;
                tids += (int64_t)ctx.outs[c].ids.len;
                tsls += (int64_t)ctx.outs[c].seq_lens.len;
                trows += ctx.outs[c].num_bins;
            }
            res->num_ids = tids;
            res->num_seq_lens = tsls;
            res->num_rows = trows;
            res->ids = (int32_t *)malloc((size_t)(tids > 0 ? tids : 1) * sizeof(int32_t));
            res->id_offs = (int64_t *)malloc((size_t)(trows + 1) * sizeof(int64_t));
            res->seq_lens = (int32_t *)malloc((size_t)(tsls > 0 ? tsls : 1) * sizeof(int32_t));
            res->sl_offs = (int64_t *)malloc((size_t)(trows + 1) * sizeof(int64_t));
            if (res->ids && res->id_offs && res->seq_lens && res->sl_offs) {
                res->id_offs[0] = 0;
                res->sl_offs[0] = 0;
                PackCopyCtx cctx = {
                    ctx.outs, num_chunks, id_bases, sl_bases, row_bases,
                    res->ids, res->seq_lens, res->id_offs, res->sl_offs, 0
                };
                atomic_init(&cctx.next_c, 0);
                int32_t cspawned = 0;
                if (threads) {
                    for (int32_t t = 1; t < nt; ++t) {
                        if (pthread_create(&threads[cspawned], NULL, pack_copy_worker, &cctx) == 0) ++cspawned;
                    }
                }
                pack_copy_worker(&cctx);
                for (int32_t t = 0; t < cspawned; ++t) pthread_join(threads[t], NULL);
            } else {
                bpe_free_result(res);
                res = NULL;
            }
        } else {
            bpe_free_result(res);
            res = NULL;
        }
    }

    free(id_bases);
    free(sl_bases);
    free(row_bases);
    free(threads);
    for (int64_t c = 0; c < num_chunks; ++c) {
        i32vec_free(&ctx.outs[c].ids);
        i32vec_free(&ctx.outs[c].seq_lens);
        free(ctx.outs[c].id_offs);
        free(ctx.outs[c].sl_offs);
    }
    free(ctx.outs);
    return res;
}

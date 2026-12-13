#define _DEFAULT_SOURCE
#include <strings.h>
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>

#ifndef BATCH_N
#define BATCH_N 255
#endif

#ifndef INV_CHUNK
#define INV_CHUNK 8
#endif

#ifndef WORKGROUP_SIZE
#define WORKGROUP_SIZE 128
#endif

#define BWD_MODE 1
#define USE_VEC4 1
#ifndef SHMEM_BWD
#define SHMEM_BWD 0
#endif

#define INV_WG_SIZE 32
#define MAX_HITS 16384
#define STRIDE_SHIFT 48

// --- CPU-side F_{2^255-19} & Ed25519 (setup + 100% exact hit verification) ---
typedef struct { uint64_t v[4]; } fe64;
typedef struct { fe64 X, Y, Z, T; } ge_p3;

static fe64 FE_D;
static ge_p3 GE_B;

static inline fe64 fe64_from_u64(uint64_t x) {
    fe64 r = {{x, 0, 0, 0}};
    return r;
}

static fe64 fe64_reduce_canonical(fe64 a) {
    static const uint64_t P[4] = {
        0xFFFFFFFFFFFFFFEDULL, 0xFFFFFFFFFFFFFFFFULL,
        0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL
    };
    for (int pass = 0; pass < 2; pass++) {
        fe64 t;
        __uint128_t br = 0;
        for (int i = 0; i < 4; i++) {
            __uint128_t d = (__uint128_t)a.v[i] - P[i] - br;
            t.v[i] = (uint64_t)d;
            br = (d >> 127) & 1;
        }
        if (!br) a = t;
    }
    return a;
}

static fe64 fe64_add(fe64 a, fe64 b) {
    fe64 r;
    __uint128_t c = 0;
    for (int i = 0; i < 4; i++) {
        __uint128_t s = (__uint128_t)a.v[i] + b.v[i] + c;
        r.v[i] = (uint64_t)s;
        c = s >> 64;
    }
    __uint128_t s = (__uint128_t)r.v[0] + c * 38;
    r.v[0] = (uint64_t)s;
    c = s >> 64;
    for (int i = 1; i < 4; i++) {
        s = (__uint128_t)r.v[i] + c;
        r.v[i] = (uint64_t)s;
        c = s >> 64;
    }
    r.v[0] += (uint64_t)(c * 38);
    return r;
}

static fe64 fe64_sub(fe64 a, fe64 b) {
    fe64 r;
    __uint128_t br = 0;
    for (int i = 0; i < 4; i++) {
        __uint128_t d = (__uint128_t)a.v[i] - b.v[i] - br;
        r.v[i] = (uint64_t)d;
        br = (d >> 127) & 1;
    }
    __uint128_t d = (__uint128_t)r.v[0] - br * 38;
    r.v[0] = (uint64_t)d;
    br = (d >> 127) & 1;
    for (int i = 1; i < 4; i++) {
        d = (__uint128_t)r.v[i] - br;
        r.v[i] = (uint64_t)d;
        br = (d >> 127) & 1;
    }
    r.v[0] -= (uint64_t)(br * 38);
    return r;
}

static fe64 fe64_mul(fe64 a, fe64 b) {
    uint64_t t[8] = {0};
    for (int i = 0; i < 4; i++) {
        __uint128_t carry = 0;
        for (int j = 0; j < 4; j++) {
            __uint128_t p = (__uint128_t)a.v[i] * b.v[j] + t[i + j] + carry;
            t[i + j] = (uint64_t)p;
            carry = p >> 64;
        }
        t[i + 4] = (uint64_t)carry;
    }
    fe64 r;
    __uint128_t carry = 0;
    for (int i = 0; i < 4; i++) {
        __uint128_t s = (__uint128_t)t[i] + (__uint128_t)t[i + 4] * 38 + carry;
        r.v[i] = (uint64_t)s;
        carry = s >> 64;
    }
    __uint128_t s = (__uint128_t)r.v[0] + carry * 38;
    r.v[0] = (uint64_t)s;
    carry = s >> 64;
    for (int i = 1; i < 4; i++) {
        s = (__uint128_t)r.v[i] + carry;
        r.v[i] = (uint64_t)s;
        carry = s >> 64;
    }
    r.v[0] += (uint64_t)(carry * 38);
    return r;
}

static fe64 fe64_pow(fe64 base, const uint64_t exp[4]) {
    fe64 r = fe64_from_u64(1);
    for (int i = 255; i >= 0; i--) {
        r = fe64_mul(r, r);
        if ((exp[i / 64] >> (i % 64)) & 1ULL) r = fe64_mul(r, base);
    }
    return r;
}

static fe64 fe64_inv(fe64 a) {
    static const uint64_t EXP[4] = {
        0xFFFFFFFFFFFFFFEBULL, 0xFFFFFFFFFFFFFFFFULL,
        0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL
    };
    return fe64_pow(a, EXP);
}

static int fe64_eq(fe64 a, fe64 b) {
    a = fe64_reduce_canonical(a);
    b = fe64_reduce_canonical(b);
    return memcmp(a.v, b.v, sizeof(a.v)) == 0;
}

static void fe64_to_u32(fe64 a, uint32_t out[8]) {
    a = fe64_reduce_canonical(a);
    for (int i = 0; i < 4; i++) {
        out[2 * i]     = (uint32_t)(a.v[i] & 0xFFFFFFFFULL);
        out[2 * i + 1] = (uint32_t)(a.v[i] >> 32);
    }
}

static void fe64_to_bytes(fe64 a, uint8_t out[32]) {
    a = fe64_reduce_canonical(a);
    for (int i = 0; i < 4; i++) {
        for (int b = 0; b < 8; b++) out[i * 8 + b] = (uint8_t)(a.v[i] >> (8 * b));
    }
}

static ge_p3 ge_zero(void) {
    ge_p3 r = { fe64_from_u64(0), fe64_from_u64(1), fe64_from_u64(1), fe64_from_u64(0) };
    return r;
}

static ge_p3 ge_add(ge_p3 p, ge_p3 q) {
    fe64 A = fe64_mul(fe64_sub(p.Y, p.X), fe64_sub(q.Y, q.X));
    fe64 B = fe64_mul(fe64_add(p.Y, p.X), fe64_add(q.Y, q.X));
    fe64 k = fe64_add(FE_D, FE_D);
    fe64 C = fe64_mul(fe64_mul(p.T, k), q.T);
    fe64 D = fe64_add(fe64_mul(p.Z, q.Z), fe64_mul(p.Z, q.Z));
    fe64 E = fe64_sub(B, A);
    fe64 F = fe64_sub(D, C);
    fe64 G = fe64_add(D, C);
    fe64 H = fe64_add(B, A);
    ge_p3 r;
    r.X = fe64_mul(E, F);
    r.Y = fe64_mul(G, H);
    r.Z = fe64_mul(F, G);
    r.T = fe64_mul(E, H);
    return r;
}

static ge_p3 ge_scalarmult(ge_p3 base, const uint8_t scalar[32]) {
    ge_p3 acc = ge_zero();
    for (int i = 255; i >= 0; i--) {
        acc = ge_add(acc, acc);
        if ((scalar[i / 8] >> (i % 8)) & 1) acc = ge_add(acc, base);
    }
    return acc;
}

static void ge_init_constants(void) {
    fe64 num = fe64_sub(fe64_from_u64(0), fe64_from_u64(121665));
    FE_D = fe64_reduce_canonical(fe64_mul(num, fe64_inv(fe64_from_u64(121666))));

    fe64 By = fe64_reduce_canonical(fe64_mul(fe64_from_u64(4), fe64_inv(fe64_from_u64(5))));
    fe64 By2 = fe64_mul(By, By);
    fe64 u = fe64_sub(By2, fe64_from_u64(1));
    fe64 v = fe64_add(fe64_mul(FE_D, By2), fe64_from_u64(1));
    fe64 uv = fe64_mul(u, fe64_inv(v));

    static const uint64_t P3_8[4] = {
        0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL,
        0xFFFFFFFFFFFFFFFFULL, 0x0FFFFFFFFFFFFFFFULL
    };
    static const uint64_t P1_4[4] = {
        0xFFFFFFFFFFFFFFFBULL, 0xFFFFFFFFFFFFFFFFULL,
        0xFFFFFFFFFFFFFFFFULL, 0x1FFFFFFFFFFFFFFFULL
    };
    fe64 Bx = fe64_pow(uv, P3_8);
    if (!fe64_eq(fe64_mul(Bx, Bx), uv)) {
        fe64 sqrt_m1 = fe64_pow(fe64_from_u64(2), P1_4);
        Bx = fe64_mul(Bx, sqrt_m1);
    }
    Bx = fe64_reduce_canonical(Bx);
    if (Bx.v[0] & 1ULL) Bx = fe64_reduce_canonical(fe64_sub(fe64_from_u64(0), Bx));

    GE_B.X = Bx;
    GE_B.Y = By;
    GE_B.Z = fe64_from_u64(1);
    GE_B.T = fe64_reduce_canonical(fe64_mul(Bx, By));

    fe64 x2 = fe64_mul(Bx, Bx);
    fe64 lhs = fe64_sub(By2, x2);
    fe64 rhs = fe64_add(fe64_from_u64(1), fe64_mul(FE_D, fe64_mul(x2, By2)));
    if (!fe64_eq(lhs, rhs)) {
        fprintf(stderr, "FATAL: Ed25519 basepoint self-test failed!\n");
        exit(1);
    }
}

static void ge_encode_pubkey(ge_p3 p, uint8_t pub[32]) {
    fe64 zi = fe64_inv(p.Z);
    fe64 x = fe64_reduce_canonical(fe64_mul(p.X, zi));
    fe64 y = fe64_reduce_canonical(fe64_mul(p.Y, zi));
    fe64_to_bytes(y, pub);
    pub[31] |= (uint8_t)((x.v[0] & 1ULL) << 7);
}

// --- SHA3-256 (Keccak-f[1600]) & Base32 ---
static void keccak_f1600(uint64_t st[25]) {
    uint8_t lfsr = 0x01;
    for (int round = 0; round < 24; round++) {
        uint64_t C[5], D[5];
        for (int x = 0; x < 5; x++)
            C[x] = st[x] ^ st[x+5] ^ st[x+10] ^ st[x+15] ^ st[x+20];
        for (int x = 0; x < 5; x++) {
            uint64_t t = C[(x + 1) % 5];
            D[x] = C[(x + 4) % 5] ^ ((t << 1) | (t >> 63));
        }
        for (int i = 0; i < 25; i++) st[i] ^= D[i % 5];

        uint64_t cur = st[1];
        int x = 1, y = 0;
        for (int t = 0; t < 24; t++) {
            int r = ((t + 1) * (t + 2) / 2) % 64;
            int nx = y, ny = (2 * x + 3 * y) % 5;
            uint64_t tmp = st[nx + 5 * ny];
            st[nx + 5 * ny] = (cur << r) | (cur >> (64 - r));
            cur = tmp;
            x = nx; y = ny;
        }

        for (int j = 0; j < 25; j += 5) {
            uint64_t b[5];
            for (int i = 0; i < 5; i++) b[i] = st[j + i];
            for (int i = 0; i < 5; i++) st[j + i] = b[i] ^ ((~b[(i + 1) % 5]) & b[(i + 2) % 5]);
        }

        uint64_t rc = 0;
        for (int j = 0; j < 7; j++) {
            if (lfsr & 1) rc |= (1ULL << ((1 << j) - 1));
            uint8_t hi = lfsr & 0x80;
            lfsr <<= 1;
            if (hi) lfsr ^= 0x71;
        }
        st[0] ^= rc;
    }
}

static void sha3_256_short(const uint8_t *in, size_t len, uint8_t out[32]) {
    uint8_t block[136] = {0};
    memcpy(block, in, len);
    block[len] = 0x06;
    block[135] |= 0x80;
    uint64_t st[25] = {0};
    for (int i = 0; i < 17; i++) {
        uint64_t w = 0;
        for (int b = 0; b < 8; b++) w |= ((uint64_t)block[i * 8 + b]) << (8 * b);
        st[i] = w;
    }
    keccak_f1600(st);
    for (int i = 0; i < 4; i++)
        for (int b = 0; b < 8; b++) out[i * 8 + b] = (uint8_t)(st[i] >> (8 * b));
}

static void pubkey_to_onion(const uint8_t pub[32], char onion[57]) {
    static const char B32[] = "abcdefghijklmnopqrstuvwxyz234567";
    uint8_t msg[48];
    memcpy(msg, ".onion checksum", 15);
    memcpy(msg + 15, pub, 32);
    msg[47] = 0x03;
    uint8_t h[32];
    sha3_256_short(msg, 48, h);

    uint8_t raw[35];
    memcpy(raw, pub, 32);
    raw[32] = h[0];
    raw[33] = h[1];
    raw[34] = 0x03;

    int bit_pos = 0;
    for (int i = 0; i < 56; i++) {
        int val = 0;
        for (int b = 0; b < 5; b++) {
            int byte_idx = bit_pos / 8;
            int bit_in_byte = 7 - (bit_pos % 8);
            val = (val << 1) | ((raw[byte_idx] >> bit_in_byte) & 1);
            bit_pos++;
        }
        onion[i] = B32[val];
    }
    onion[56] = '\0';
}

static int base32_val(char c) {
    c = (char)tolower((unsigned char)c);
    if (c >= 'a' && c <= 'z') return c - 'a';
    if (c >= '2' && c <= '7') return 26 + (c - '2');
    return -1;
}

static void scalar_add_i64(uint8_t s[32], int64_t delta) {
    uint64_t w[4];
    for (int i = 0; i < 4; i++) {
        w[i] = 0;
        for (int b = 0; b < 8; b++) w[i] |= ((uint64_t)s[i * 8 + b]) << (8 * b);
    }
    if (delta >= 0) {
        __uint128_t sum = (__uint128_t)w[0] + (uint64_t)delta;
        w[0] = (uint64_t)sum;
        uint64_t c = (uint64_t)(sum >> 64);
        for (int i = 1; i < 4 && c; i++) {
            sum = (__uint128_t)w[i] + c;
            w[i] = (uint64_t)sum;
            c = (uint64_t)(sum >> 64);
        }
    } else {
        uint64_t mag = (uint64_t)(-(delta + 1)) + 1ULL;
        uint64_t br = (w[0] < mag) ? 1 : 0;
        w[0] -= mag;
        for (int i = 1; i < 4 && br; i++) {
            uint64_t nb = (w[i] < br) ? 1 : 0;
            w[i] -= br;
            br = nb;
        }
    }
    for (int i = 0; i < 4; i++)
        for (int b = 0; b < 8; b++) s[i * 8 + b] = (uint8_t)(w[i] >> (8 * b));
}

static void scalar_add_u64_shifted(uint8_t s[32], uint64_t val, int shift_bits) {
    uint64_t w[4];
    for (int i = 0; i < 4; i++) {
        w[i] = 0;
        for (int b = 0; b < 8; b++) w[i] |= ((uint64_t)s[i * 8 + b]) << (8 * b);
    }
    int wi = shift_bits / 64;
    int bi = shift_bits % 64;
    __uint128_t add = ((__uint128_t)val) << bi;
    __uint128_t c = 0;
    for (int i = wi; i < 4; i++) {
        __uint128_t part = (i == wi) ? (add & 0xFFFFFFFFFFFFFFFFULL) :
                           (i == wi + 1) ? (add >> 64) : 0;
        __uint128_t sum = (__uint128_t)w[i] + part + c;
        w[i] = (uint64_t)sum;
        c = sum >> 64;
    }
    for (int i = 0; i < 4; i++)
        for (int b = 0; b < 8; b++) s[i * 8 + b] = (uint8_t)(w[i] >> (8 * b));
}

static void read_urandom(uint8_t *buf, size_t n) {
    FILE *f = fopen("/dev/urandom", "rb");
    if (!f || fread(buf, 1, n, f) != n) {
        fprintf(stderr, "Failed to read /dev/urandom\n");
        exit(1);
    }
    fclose(f);
}

static void save_tor_v3_key(const char *onion, const uint8_t a_hit[32], const uint8_t pub[32]) {
    char dir[128], path[256];
    snprintf(dir, sizeof(dir), "%s.onion", onion);
    mkdir(dir, 0700);

    snprintf(path, sizeof(path), "%s/hostname", dir);
    FILE *f = fopen(path, "wb");
    if (f) { fprintf(f, "%s.onion\n", onion); fclose(f); }

    uint8_t pub_hdr[32] = "== ed25519v1-public: type0 ==\0\0";
    snprintf(path, sizeof(path), "%s/hs_ed25519_public_key", dir);
    f = fopen(path, "wb");
    if (f) { fwrite(pub_hdr, 1, 32, f); fwrite(pub, 1, 32, f); fclose(f); }

    uint8_t sec_hdr[32] = "== ed25519v1-secret: type0 ==\0\0";
    uint8_t rh[32];
    read_urandom(rh, 32);
    snprintf(path, sizeof(path), "%s/hs_ed25519_secret_key", dir);
    f = fopen(path, "wb");
    if (f) {
        fwrite(sec_hdr, 1, 32, f);
        fwrite(a_hit, 1, 32, f);
        fwrite(rh, 1, 32, f);
        fclose(f);
        chmod(path, 0600);
    }
}

// --- Vulkan structures & helpers ---
typedef struct { uint32_t a[8], b[8]; } QPair;
#if BWD_MODE == 1
typedef struct { uint32_t a[8], b[8], c[8]; } QBwdEntry;
#else
typedef struct { uint32_t a[8], b[8]; } QBwdEntry;
#endif
typedef struct { uint32_t tid, iter; int32_t k_signed; uint32_t pad; } HitRecord;
typedef struct {
    uint32_t hit_count, pad0, pad1, pad2;
    HitRecord hits[MAX_HITS];
} HitBufData;
typedef struct {
    uint32_t num_threads, iter_idx, target0, target1, mask0, mask1;
} PushConst;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *mapped;
    VkDeviceSize size;
} GpuBuf;

#define VK_CHECK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "Vulkan error %d at line %d\n", _r, __LINE__); exit(1); } } while (0)

static uint32_t find_mem_type(VkPhysicalDevice phys, uint32_t filter, VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((filter & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    return UINT32_MAX;
}

static GpuBuf create_buf(VkPhysicalDevice phys, VkDevice dev, VkDeviceSize size,
                         VkBufferUsageFlags usage, int host_visible) {
    GpuBuf gb = {0};
    gb.size = size;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &gb.buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, gb.buf, &mr);

    uint32_t mt = UINT32_MAX;
    if (host_visible) {
        mt = find_mem_type(phys, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt == UINT32_MAX) {
            mt = find_mem_type(phys, mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
    } else {
        mt = find_mem_type(phys, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt
    };
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &gb.mem));
    VK_CHECK(vkBindBufferMemory(dev, gb.buf, gb.mem, 0));
    if (host_visible) {
        VK_CHECK(vkMapMemory(dev, gb.mem, 0, size, 0, &gb.mapped));
    }
    return gb;
}

static VkPipeline create_compute_pipe(VkDevice dev, VkPipelineLayout pl, const char *spv_path) {
    FILE *f = fopen(spv_path, "rb");
    if (!f) { fprintf(stderr, "Cannot open shader %s (run 'make' first)\n", spv_path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    uint8_t *buf = malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) exit(1);
    fclose(f);

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = (size_t)sz, .pCode = (const uint32_t *)buf
    };
    VkShaderModule sm;
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
    free(buf);

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main"
        },
        .layout = pl
    };
    VkPipeline pipe;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));
    vkDestroyShaderModule(dev, sm, NULL);
    return pipe;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int verify_and_save_hits(const HitBufData *hb, uint64_t disp_idx, uint32_t iters,
                                const uint8_t a_base[32], const char *prefix, size_t plen,
                                uint32_t target0, uint32_t mask0,
                                double t_start, uint64_t total_keys, int keep_going) {
    if (hb->hit_count == 0) return 0;
    uint32_t cnt = hb->hit_count < MAX_HITS ? hb->hit_count : MAX_HITS;
    uint32_t hi_mask = mask0 & 0xFFFFE000u;
    uint32_t hi_tgt  = target0 & hi_mask;

    for (uint32_t i = 0; i < cnt; i++) {
        HitRecord hr = hb->hits[i];
        uint8_t a_hit[32];
        memcpy(a_hit, a_base, 32);
        scalar_add_u64_shifted(a_hit, (uint64_t)hr.tid, STRIDE_SHIFT + 3);
        int64_t batch_idx = (int64_t)(disp_idx * iters + hr.iter);
        int64_t offset_8g = batch_idx * (2 * BATCH_N + 1) + hr.k_signed;
        scalar_add_i64(a_hit, offset_8g * 8LL);

        ge_p3 P_ver = ge_scalarmult(GE_B, a_hit);
        uint8_t pub[32];
        ge_encode_pubkey(P_ver, pub);

        // Fast sanity check: GPU prefilter must never emit a point outside [hi_tgt, hi_tgt + 2014]
        uint32_t y0 = (uint32_t)pub[0] | ((uint32_t)pub[1] << 8) |
                      ((uint32_t)pub[2] << 16) | ((uint32_t)pub[3] << 24);
        if (hr.k_signed != 0 && hi_mask != 0) {
            int ok_pref = (((y0 & hi_mask) == hi_tgt) ||
                           (((y0 - 4902u) & hi_mask) == hi_tgt) || (((y0 + 4902u) & hi_mask) == hi_tgt));
            if (!ok_pref) {
                fprintf(stderr, "\n[BUG] GPU candidate outside prefilter bound! tid=%u iter=%u k=%d y0=%08x\n",
                        hr.tid, hr.iter, hr.k_signed, y0);
                exit(1);
            }
        }

        // Exact prefix match check on full pubkey
        char onion[57];
        pubkey_to_onion(pub, onion);
        if (strncasecmp(onion, prefix, plen) == 0) {
            printf("\n[FOUND] %s.onion (%.2fs, %.2fM keys)\n",
                   onion, now_sec() - t_start, total_keys / 1e6);
            save_tor_v3_key(onion, a_hit, pub);
            printf("Saved to ./%s.onion/\n", onion);
            fflush(stdout);
            if (!keep_going) return 1;
        }
    }
    return 0;
}

static void record_cb(VkCommandBuffer cb, VkPipelineLayout pl, VkDescriptorSet ds,
                      VkPipeline pipe_fwd, VkPipeline pipe_inv, VkPipeline pipe_step, VkPipeline pipe_bwd,
                      VkQueryPool qp, uint32_t num_threads, uint32_t iters,
                      uint32_t target0, uint32_t target1, uint32_t mask0, uint32_t mask1) {
    VkCommandBufferBeginInfo cbbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));

    if (qp != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cb, qp, 0, 5);
    }

    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);

    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
    };

    uint32_t fwd_groups = num_threads / WORKGROUP_SIZE;
    uint32_t inv_groups = (num_threads / INV_CHUNK) / INV_WG_SIZE;

    for (uint32_t it = 0; it < iters; it++) {
        PushConst pc = { num_threads, it, target0, target1, mask0, mask1 };
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

        if (qp != VK_NULL_HANDLE && it == 0) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 0);
        }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_fwd);
        vkCmdDispatch(cb, fwd_groups, 1, 1);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        if (qp != VK_NULL_HANDLE && it == 0) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 1);
        }

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_inv);
        vkCmdDispatch(cb, inv_groups, 1, 1);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        if (qp != VK_NULL_HANDLE && it == 0) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 2);
        }

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_step);
        vkCmdDispatch(cb, fwd_groups, 1, 1);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        if (qp != VK_NULL_HANDLE && it == 0) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 3);
        }

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bwd);
        vkCmdDispatch(cb, fwd_groups, 1, 1);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        if (qp != VK_NULL_HANDLE && it == 0) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 4);
        }
    }

    VK_CHECK(vkEndCommandBuffer(cb));
}

int main(int argc, char **argv) {
    int keep_going = 0;
    int profile_mode = 0;
    int argi = 1;
    while (argi < argc && argv[argi][0] == '-') {
        if (strcmp(argv[argi], "-k") == 0 || strcmp(argv[argi], "--keep") == 0) {
            keep_going = 1;
        } else if (strcmp(argv[argi], "-p") == 0 || strcmp(argv[argi], "--profile") == 0) {
            profile_mode = 1;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[argi]);
            return 1;
        }
        argi++;
    }
    if (argc - argi < 1) {
        fprintf(stderr, "Usage: %s [-k] [-p] <prefix> [num_threads=32768] [iters=2] [sleep_ms=0]\n", argv[0]);
        return 1;
    }

    const char *prefix = argv[argi];
    size_t plen = strlen(prefix);
    if (plen < 4 || plen > 12) {
        fprintf(stderr, "Prefix length must be 4..12 Base32 chars (a-z, 2-7)\n");
        return 1;
    }

    uint32_t align_t = (uint32_t)(INV_CHUNK * INV_WG_SIZE);
    if (align_t < WORKGROUP_SIZE) align_t = WORKGROUP_SIZE;

    uint32_t num_threads = (argc - argi >= 2) ? (uint32_t)atoi(argv[argi + 1]) : 32768u;
    if (num_threads < align_t) num_threads = align_t;
    num_threads = ((num_threads + align_t - 1u) / align_t) * align_t;

    uint32_t iters = (argc - argi >= 3) ? (uint32_t)atoi(argv[argi + 2]) : 2u;
    if (iters == 0) iters = 1;
    int sleep_ms = (argc - argi >= 4) ? atoi(argv[argi + 3]) : 0;

    uint8_t tb[8] = {0}, mb[8] = {0};
    int bit_pos = 0;
    for (size_t i = 0; i < plen; i++) {
        int v = base32_val(prefix[i]);
        if (v < 0) { fprintf(stderr, "Invalid Base32 char: %c\n", prefix[i]); return 1; }
        for (int b = 4; b >= 0; b--) {
            int bi = bit_pos / 8, bib = 7 - (bit_pos % 8);
            if ((v >> b) & 1) tb[bi] |= (uint8_t)(1u << bib);
            mb[bi] |= (uint8_t)(1u << bib);
            bit_pos++;
        }
    }
    uint32_t target0 = tb[0] | (tb[1] << 8) | (tb[2] << 16) | (tb[3] << 24);
    uint32_t target1 = tb[4] | (tb[5] << 8) | (tb[6] << 16) | (tb[7] << 24);
    uint32_t mask0   = mb[0] | (mb[1] << 8) | (mb[2] << 16) | (mb[3] << 24);
    uint32_t mask1   = mb[4] | (mb[5] << 8) | (mb[6] << 16) | (mb[7] << 24);

    ge_init_constants();
    uint8_t h_empty[32];
    sha3_256_short((const uint8_t *)"", 0, h_empty);
    if (h_empty[0] != 0xa7 || h_empty[1] != 0xff || h_empty[2] != 0xc6) {
        fprintf(stderr, "FATAL: SHA3-256 self-test failed!\n");
        return 1;
    }

    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    VkInstance inst;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t dev_cnt = 1;
    VkPhysicalDevice phys;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &dev_cnt, &phys));
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);

    VkPhysicalDeviceFeatures avail_feats;
    vkGetPhysicalDeviceFeatures(phys, &avail_feats);
(void)avail_feats;

    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_cnt, NULL);
    VkQueueFamilyProperties *qfs = malloc(qf_cnt * sizeof(*qfs));
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_cnt, qfs);
    uint32_t qf_idx = 0;
    uint32_t ts_valid_bits = 0;
    for (uint32_t i = 0; i < qf_cnt; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qf_idx = i;
            ts_valid_bits = qfs[i].timestampValidBits;
            break;
        }
    }
    free(qfs);

    int can_profile = profile_mode && props.limits.timestampComputeAndGraphics && (ts_valid_bits > 0);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo dqci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qf_idx, .queueCount = 1, .pQueuePriorities = &prio
    };
    VkPhysicalDeviceFeatures enabled_feats = {0};
/* pure 32-bit shaders: zero shaderInt64 requirement */
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &dqci,
        .pEnabledFeatures = &enabled_feats
    };
    VkDevice dev;
    VK_CHECK(vkCreateDevice(phys, &dci, NULL, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, qf_idx, 0, &queue);

    VkDeviceSize scratch_bytes = (VkDeviceSize)num_threads * (BATCH_N * 2ULL + 3ULL) * 32ULL;
    VkDeviceSize state_bytes   = (VkDeviceSize)num_threads * 3ULL * 32ULL;
    VkDeviceSize total_bytes   = (VkDeviceSize)num_threads * 32ULL;

    printf("GPU: %s | v14 mul_add+AB shmem=%d | wg=%d, threads=%u (inv=%u), batch=%d (%d keys), inv_chunk=%d, iters=%u, scratch=%.1fMB\n",
           props.deviceName, SHMEM_BWD,
           WORKGROUP_SIZE, num_threads, num_threads / INV_CHUNK,
           BATCH_N, 2 * BATCH_N + 1, INV_CHUNK, iters, (double)scratch_bytes / (1024.0 * 1024.0));

    VkDescriptorType q_dtype = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    GpuBuf q_fwd_buf   = create_buf(phys, dev, (BATCH_N + 1) * sizeof(QPair), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1);
    GpuBuf q_bwd_buf   = create_buf(phys, dev, (BATCH_N + 1) * sizeof(QBwdEntry), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1);
    GpuBuf st_buf      = create_buf(phys, dev, state_bytes,   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1);
    GpuBuf hit_buf[2];
    hit_buf[0]         = create_buf(phys, dev, sizeof(HitBufData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1);
    hit_buf[1]         = create_buf(phys, dev, sizeof(HitBufData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1);
    GpuBuf scratch_buf = create_buf(phys, dev, scratch_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    GpuBuf totals_buf  = create_buf(phys, dev, total_bytes,   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    VkDeviceSize step_bytes = (VkDeviceSize)num_threads * ((BWD_MODE == 1) ? 4ULL : 3ULL) * 32ULL;
    GpuBuf step_buf    = create_buf(phys, dev, step_bytes,    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);

    // Build split Q_fwd & Q_bwd tables
    uint8_t s8[32] = {8};
    ge_p3 G8 = ge_scalarmult(GE_B, s8);
    ge_p3 acc = ge_zero();
    QPair *qf     = (QPair *)q_fwd_buf.mapped;
    QBwdEntry *qb = (QBwdEntry *)q_bwd_buf.mapped;
    fe64 d2 = fe64_mul(FE_D, FE_D);
    for (int k = 0; k < BATCH_N; k++) {
        acc = ge_add(acc, G8);
        fe64 zi    = fe64_inv(acc.Z);
        fe64 x     = fe64_mul(acc.X, zi);
        fe64 y     = fe64_mul(acc.Y, zi);
        fe64 inv_y = fe64_inv(y);
        fe64 x2    = fe64_mul(x, x);
        fe64 xy    = fe64_mul(x, y);
        fe64 alpha = inv_y;
        fe64 neg_b = fe64_sub(fe64_from_u64(0), fe64_mul(d2, fe64_mul(x2, y)));
        fe64 s     = fe64_mul(x, inv_y);
        fe64_to_u32(alpha, qf[k].a);
        fe64_to_u32(neg_b, qf[k].b);
#if BWD_MODE == 1
        fe64_to_u32(x2,    qb[k].a);
        fe64_to_u32(s,     qb[k].b);
        fe64_to_u32(xy,    qb[k].c);
#else
        fe64 w = fe64_mul(FE_D, xy);
        fe64_to_u32(w,     qb[k].a);
        fe64_to_u32(s,     qb[k].b);
#endif
    }
    uint8_t s_step[32] = {0};
    uint32_t step_8 = (2u * (uint32_t)BATCH_N + 1u) * 8u;
    s_step[0] = (uint8_t)(step_8 & 0xFF);
    s_step[1] = (uint8_t)((step_8 >> 8) & 0xFF);
    s_step[2] = (uint8_t)((step_8 >> 16) & 0xFF);
    ge_p3 Qs = ge_scalarmult(GE_B, s_step);
    {
        fe64 zi      = fe64_inv(Qs.Z);
        fe64 qsx     = fe64_mul(Qs.X, zi);
        fe64 qsy     = fe64_mul(Qs.Y, zi);
        fe64 inv2    = fe64_inv(fe64_from_u64(2));
        fe64 qs_w    = fe64_mul(FE_D, fe64_mul(qsx, qsy));
        fe64 qs_diff = fe64_mul(fe64_sub(qsy, qsx), inv2);
        fe64 qs_sum  = fe64_mul(fe64_add(qsy, qsx), inv2);
        fe64_to_u32(qs_w,              qf[BATCH_N].a);
        fe64_to_u32(fe64_from_u64(0),  qf[BATCH_N].b);
        fe64_to_u32(qs_diff,           qb[BATCH_N].a);
        fe64_to_u32(qs_sum,            qb[BATCH_N].b);
#if BWD_MODE == 1
        fe64_to_u32(FE_D,              qb[BATCH_N].c);
#endif
    }

    // Initialize thread states in Coalesced SoA layout
    uint8_t a_base[32];
    read_urandom(a_base, 32);
    a_base[0] &= 248;
    a_base[31] = (a_base[31] & 0x1F) | 0x40;

    uint8_t s_stride[32] = {0};
    s_stride[(STRIDE_SHIFT + 3) / 8] = (uint8_t)(1u << ((STRIDE_SHIFT + 3) % 8));
    ge_p3 P_stride = ge_scalarmult(GE_B, s_stride);

    ge_p3 *pts = malloc(num_threads * sizeof(ge_p3));
    fe64 *zprod = malloc(num_threads * sizeof(fe64));
    pts[0] = ge_scalarmult(GE_B, a_base);
    zprod[0] = pts[0].Z;
    for (uint32_t i = 1; i < num_threads; i++) {
        pts[i] = ge_add(pts[i - 1], P_stride);
        zprod[i] = fe64_mul(zprod[i - 1], pts[i].Z);
    }
    fe64 zinv_all = fe64_inv(zprod[num_threads - 1]);
    uint32_t *st_soa = (uint32_t *)st_buf.mapped;
    for (int i = (int)num_threads - 1; i >= 0; i--) {
        fe64 zi = (i > 0) ? fe64_mul(zinv_all, zprod[i - 1]) : zinv_all;
        if (i > 0) zinv_all = fe64_mul(zinv_all, pts[i].Z);
        fe64 x = fe64_mul(pts[i].X, zi);
        fe64 y = fe64_mul(pts[i].Y, zi);
        fe64 t = fe64_mul(x, y);
        uint32_t xu[8], yu[8], tu[8];
        fe64_to_u32(x, xu);
        fe64_to_u32(y, yu);
        fe64_to_u32(t, tu);
#if USE_VEC4
        for (uint32_t half = 0; half < 2; half++) {
            uint32_t idx0 = ((0u * 2u + half) * num_threads + (uint32_t)i) * 4u;
            uint32_t idx1 = ((1u * 2u + half) * num_threads + (uint32_t)i) * 4u;
            uint32_t idx2 = ((2u * 2u + half) * num_threads + (uint32_t)i) * 4u;
            for (uint32_t c = 0; c < 4; c++) {
                st_soa[idx0 + c] = xu[half * 4u + c];
                st_soa[idx1 + c] = yu[half * 4u + c];
                st_soa[idx2 + c] = tu[half * 4u + c];
            }
        }
#else
        for (uint32_t limb = 0; limb < 8; limb++) {
            st_soa[(0u * 8u + limb) * num_threads + (uint32_t)i] = xu[limb];
            st_soa[(1u * 8u + limb) * num_threads + (uint32_t)i] = yu[limb];
            st_soa[(2u * 8u + limb) * num_threads + (uint32_t)i] = tu[limb];
        }
#endif
    }
    free(pts);
    free(zprod);

    VkDescriptorSetLayoutBinding bindings[7] = {
        { 0, q_dtype, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1, q_dtype, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL }
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 7, .pBindings = bindings
    };
    VkDescriptorSetLayout dsl;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(PushConst)
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr
    };
    VkPipelineLayout pl;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));

    VkPipeline pipe_fwd  = create_compute_pipe(dev, pl, "fwd.spv");
    VkPipeline pipe_inv  = create_compute_pipe(dev, pl, "inv.spv");
    VkPipeline pipe_step = create_compute_pipe(dev, pl, "step.spv");
    VkPipeline pipe_bwd  = create_compute_pipe(dev, pl, "bwd.spv");

    VkDescriptorPoolSize pool_size = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 14 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = &pool_size
    };
    VkDescriptorPool dp;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));

    VkDescriptorSetLayout dsls[2] = { dsl, dsl };
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dp, .descriptorSetCount = 2, .pSetLayouts = dsls
    };
    VkDescriptorSet ds[2];
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, ds));

    for (int s = 0; s < 2; s++) {
        VkDescriptorBufferInfo dbis[7] = {
            { q_fwd_buf.buf,   0, q_fwd_buf.size },
            { q_bwd_buf.buf,   0, q_bwd_buf.size },
            { st_buf.buf,      0, st_buf.size },
            { hit_buf[s].buf,  0, hit_buf[s].size },
            { scratch_buf.buf, 0, scratch_buf.size },
            { totals_buf.buf,  0, totals_buf.size },
            { step_buf.buf,    0, step_buf.size }
        };
        VkWriteDescriptorSet wds[7];
        for (int i = 0; i < 7; i++) {
            wds[i] = (VkWriteDescriptorSet){
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = ds[s], .dstBinding = (uint32_t)i, .descriptorCount = 1,
                .descriptorType = (i < 2) ? q_dtype : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .pBufferInfo = &dbis[i]
            };
        }
        vkUpdateDescriptorSets(dev, 7, wds, 0, NULL);
    }

    VkQueryPool qp[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    if (can_profile) {
        VkQueryPoolCreateInfo qpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 5
        };
        VK_CHECK(vkCreateQueryPool(dev, &qpci, NULL, &qp[0]));
        VK_CHECK(vkCreateQueryPool(dev, &qpci, NULL, &qp[1]));
    }

    VkCommandPoolCreateInfo cmdpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = qf_idx
    };
    VkCommandPool cmdp;
    VK_CHECK(vkCreateCommandPool(dev, &cmdpci, NULL, &cmdp));

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmdp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 2
    };
    VkCommandBuffer cb[2];
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, cb));

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence[2];
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence[0]));
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence[1]));

    for (int s = 0; s < 2; s++) {
        record_cb(cb[s], pl, ds[s], pipe_fwd, pipe_inv, pipe_step, pipe_bwd, qp[s],
                  num_threads, iters, target0, target1, mask0, mask1);
    }

    HitBufData *hb[2] = { (HitBufData *)hit_buf[0].mapped, (HitBufData *)hit_buf[1].mapped };
    VkSubmitInfo si[2];
    for (int s = 0; s < 2; s++) {
        si[s] = (VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1, .pCommandBuffers = &cb[s]
        };
    }

    printf("Searching for prefix: '%s' ...\n", prefix);
    double t_start = now_sec(), t_last = t_start;
    uint64_t total_keys = 0, keys_since = 0;
    uint64_t keys_per_dispatch = (uint64_t)num_threads * (2ULL * BATCH_N + 1ULL) * iters;
    int prof_printed = 0;

    if (sleep_ms > 0) {
        for (uint64_t disp = 0; ; disp++) {
            hb[0]->hit_count = 0;
            VK_CHECK(vkResetFences(dev, 1, &fence[0]));
            VK_CHECK(vkQueueSubmit(queue, 1, &si[0], fence[0]));
            VK_CHECK(vkWaitForFences(dev, 1, &fence[0], VK_TRUE, UINT64_MAX));

            total_keys += keys_per_dispatch;
            keys_since += keys_per_dispatch;

            if (verify_and_save_hits(hb[0], disp, iters, a_base, prefix, plen, target0, mask0,
                                     t_start, total_keys, keep_going)) {
                return 0;
            }

            double now = now_sec();
            if (now - t_last >= 1.0) {
                double rate = keys_since / (now - t_last) / 1e6;
                printf("\rSpeed: %.2f Mkeys/s | Total: %.2f Mkeys", rate, total_keys / 1e6);
                fflush(stdout);
                keys_since = 0;
                t_last = now;
            }
            usleep((useconds_t)sleep_ms * 1000u);
        }
    } else {
        uint64_t slot_disp[2] = {0, 1};
        uint64_t next_disp = 2;

        hb[0]->hit_count = 0;
        VK_CHECK(vkQueueSubmit(queue, 1, &si[0], fence[0]));
        hb[1]->hit_count = 0;
        VK_CHECK(vkQueueSubmit(queue, 1, &si[1], fence[1]));

        int cur = 0;
        for (;;) {
            VK_CHECK(vkWaitForFences(dev, 1, &fence[cur], VK_TRUE, UINT64_MAX));

            if (can_profile && !prof_printed && slot_disp[cur] == 4) {
                uint64_t ts[5] = {0};
                if (vkGetQueryPoolResults(dev, qp[cur], 0, 5, sizeof(ts), ts, sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                    double ms_per_tick = (double)props.limits.timestampPeriod * 1e-6;
                    double t_fwd  = (double)(ts[1] - ts[0]) * ms_per_tick;
                    double t_inv  = (double)(ts[2] - ts[1]) * ms_per_tick;
                    double t_step = (double)(ts[3] - ts[2]) * ms_per_tick;
                    double t_bwd  = (double)(ts[4] - ts[3]) * ms_per_tick;
                    double t_tot  = t_fwd + t_inv + t_step + t_bwd;
                    if (t_tot > 0.0) {
                        printf("\n[PROFILE 1-iter] FWD=%.2fms (%.1f%%) | INV=%.2fms (%.1f%%) | STEP=%.2fms (%.1f%%) | BWD=%.2fms (%.1f%%) | Sum=%.2fms (%.1f Mkeys/s)\n",
                               t_fwd,  100.0 * t_fwd / t_tot,
                               t_inv,  100.0 * t_inv / t_tot,
                               t_step, 100.0 * t_step / t_tot,
                               t_bwd,  100.0 * t_bwd / t_tot,
                               t_tot, ((double)num_threads * (2.0 * BATCH_N + 1.0)) / (t_tot * 1e3));
                        fflush(stdout);
                    }
                }
                prof_printed = 1;
            }

            total_keys += keys_per_dispatch;
            keys_since += keys_per_dispatch;

            if (verify_and_save_hits(hb[cur], slot_disp[cur], iters, a_base, prefix, plen, target0, mask0,
                                     t_start, total_keys, keep_going)) {
                vkDeviceWaitIdle(dev);
                return 0;
            }

            hb[cur]->hit_count = 0;
            slot_disp[cur] = next_disp++;
            VK_CHECK(vkResetFences(dev, 1, &fence[cur]));
            VK_CHECK(vkQueueSubmit(queue, 1, &si[cur], fence[cur]));

            double now = now_sec();
            if (now - t_last >= 1.0) {
                double rate = keys_since / (now - t_last) / 1e6;
                printf("\rSpeed: %.2f Mkeys/s | Total: %.2f Mkeys", rate, total_keys / 1e6);
                fflush(stdout);
                keys_since = 0;
                t_last = now;
            }
            cur ^= 1;
        }
    }
    return 0;
}

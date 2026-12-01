// SPDX-License-Identifier: MIT
#ifndef BOX64_EVEX_H
#define BOX64_EVEX_H

#include <stdint.h>

enum {
    EVEX_MAP_0F = 1,
    EVEX_MAP_0F38 = 2,
    EVEX_MAP_0F3A = 3,
};

enum {
    EVEX_PP_NONE = 0,
    EVEX_PP_66 = 1,
    EVEX_PP_F3 = 2,
    EVEX_PP_F2 = 3,
};

/*
 * Prefix information shared by interpreter and DynaRec instruction handlers.
 * The leading 62 byte is consumed by the caller; p0/p1/p2 are the next bytes.
 *
 * Store decoded extension bits as ordinary 0/1 values, not inverted encodings.
 * Instruction handlers still decide whether an operand is a vector register,
 * a GPR, an opmask register or a VSIB index. In particular:
 * - r/r2 extend ModRM.reg to a five-bit vector-register number;
 * - rex_b extends a memory GPR base by eight, or a register r/m operand by eight;
 * - x extends a memory GPR index by eight, but a register r/m operand by sixteen;
 * - the high bit of v is decoded V', which some VSIB instructions use for their
 *   vector index instead of an ordinary vvvv source-register operand.
 */
typedef struct evex_s {
    uint8_t p0, p1, p2;
    uint8_t r, r2, x, rex_b;
    uint8_t w, map, pp;
    uint8_t v;
    uint8_t ll, z, b, aaa;
} evex_t;

/*
 * Parse only the structural legacy EVEX prefix used by AVX-512.
 * The opcode/form layer must separately validate LL, W, vvvv, z/aaa and b:
 * LL may encode rounding rather than vector length, and b may mean broadcast,
 * SAE or embedded rounding depending on the opcode and ModRM addressing mode.
 * Tuple type and disp8 scaling also require instruction information.
 *
 * P0[3:2] must be zero, P0[1:0] selects maps 1-3, and P1[2] must be one.
 * Execution-mode and preceding legacy-prefix checks belong to the caller.
 * Maps 4-7 and their newer encodings are deliberately outside this interface.
 * No CPU feature is advertised or execution handler enabled by decoding here.
 * Return zero on an invalid prefix or null output, leaving output unchanged.
 */
static inline int evex_decode_prefix(evex_t* output, uint8_t p0, uint8_t p1, uint8_t p2)
{
    if (!output || (p0 & 0x0c) || !(p0 & 3) || !(p1 & 4))
        return 0;

    unsigned inverse0 = p0 ^ 0xffu;
    unsigned inverse1 = p1 ^ 0xffu;
    unsigned inverse2 = p2 ^ 0xffu;
    evex_t decoded = {
        .p0 = p0, .p1 = p1, .p2 = p2,
        .r = (inverse0 >> 7) & 1,
        .r2 = (inverse0 >> 4) & 1,
        .x = (inverse0 >> 6) & 1,
        .rex_b = (inverse0 >> 5) & 1,
        .w = (p1 >> 7) & 1,
        .map = p0 & 3,
        .pp = p1 & 3,
        .v = ((inverse1 >> 3) & 15) | ((inverse2 & 8) << 1),
        .ll = (p2 >> 5) & 3,
        .z = (p2 >> 7) & 1,
        .b = (p2 >> 4) & 1,
        .aaa = p2 & 7,
    };
    *output = decoded;
    return 1;
}

/* ModRM.reg denotes the register operand even when ModRM.r/m denotes memory. */
static inline uint8_t evex_modrm_reg(const evex_t* evex, uint8_t modrm)
{
    return ((modrm >> 3) & 7) | (evex->r << 3) | (evex->r2 << 4);
}

/*
 * Decode a register r/m source only. A memory operand needs ordinary effective
 * address or VSIB decoding, where the same extension bits have different roles.
 */
static inline int evex_modrm_rm_register(const evex_t* evex, uint8_t modrm)
{
    if ((modrm & 0xc0) != 0xc0)
        return -1;
    return (modrm & 7) | (evex->rex_b << 3) | (evex->x << 4);
}

/* Use only for instruction forms that assign the vvvv/V' field to a register. */
static inline uint8_t evex_v_register(const evex_t* evex)
{
    return evex->v;
}

#endif

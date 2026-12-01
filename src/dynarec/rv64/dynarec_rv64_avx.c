// SPDX-License-Identifier: MIT
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <errno.h>

#include "debug.h"
#include "box64context.h"
#include "box64cpu.h"
#include "emu/x64emu_private.h"
#include "x64emu.h"
#include "box64stack.h"
#include "callback.h"
#include "emu/x64run_private.h"
#include "x64trace.h"
#include "dynarec_native.h"

#include "rv64_printer.h"
#include "dynarec_rv64_private.h"
#include "dynarec_rv64_functions.h"
#include "../dynarec_helper.h"

static const char* avx_prefix_string(uint16_t p)
{
    switch (p) {
        case VEX_P_NONE: return "0";
        case VEX_P_66: return "66";
        case VEX_P_F2: return "F2";
        case VEX_P_F3: return "F3";
        default: return "??";
    }
}
static const char* avx_map_string(uint16_t m)
{
    switch (m) {
        case VEX_M_NONE: return "0";
        case VEX_M_0F: return "0F";
        case VEX_M_0F38: return "0F38";
        case VEX_M_0F3A: return "0F3A";
        default: return "??";
    }
}

/*
 * MVP path 3: emit RVV code for unmasked register-register EVEX.512 VPADDD.
 *
 * The current SIMD allocator/dataflow tracks at most 256 bits per guest
 * register. Instead of extending that allocator for one instruction, this MVP
 * flushes cached state, assembles full ZMM values in temporary RVV registers,
 * and stores the result back to architectural memory. The code below runs at
 * translation time: VLE/VADD/VSE macros emit instructions executed later.
 *
 * All vector configurations are e32/m1 with tail/mask undisturbed (tu/mu).
 * A temporary holds four or eight input lanes; slide-up assembles:
 *   dst = [XMM lanes 0-3 | YMM-high lanes 4-7 | ZMM-high lanes 8-15].
 * This deliberately favors an explicit state boundary over register caching.
 */
static void evex512_address(dynarec_rv64_t* dyn, int ninst, size_t offset)
{
    /*
     * zmm_hi256 is at the end of x64emu_t and may exceed a signed 12-bit
     * load/store/ADDI offset. Materialize the whole offset, then add runtime Emu.
     */
    MOV64x(x2, offset);
    ADD(x2, xEmu, x2);
}

static void evex512_load(dynarec_rv64_t* dyn, int ninst, int dst, int tmp, int reg)
{
    // VL4: read each existing 128-bit piece into the low four RVV elements.
    rvv_set_config(dyn, ninst, x1, VECTOR_SEW32, VECTOR_LMUL1, 4);
    evex512_address(dyn, ninst, XMMOFF(reg));
    VLE_V(dst, x2, VECTOR_SEW32, VECTOR_UNMASKED, VECTOR_NFIELD1);
    evex512_address(dyn, ninst, YMMOFF(reg));
    VLE_V(tmp, x2, VECTOR_SEW32, VECTOR_UNMASKED, VECTOR_NFIELD1);

    rvv_set_config(dyn, ninst, x1, VECTOR_SEW32, VECTOR_LMUL1, 8);
    // Keep dst[0..3]; insert the YMM-high piece into dst[4..7].
    VSLIDEUP_VI(dst, tmp, 4, VECTOR_UNMASKED);
    // VL8: load the separate upper 256 bits into tmp[0..7].
    evex512_address(dyn, ninst, ZMMHI256OFF(reg));
    VLE_V(tmp, x2, VECTOR_SEW32, VECTOR_UNMASKED, VECTOR_NFIELD1);

    rvv_set_config(dyn, ninst, x1, VECTOR_SEW32, VECTOR_LMUL1, 16);
    // VL16: keep the assembled low half and fill dst[8..15].
    VSLIDEUP_VI(dst, tmp, 8, VECTOR_UNMASKED);
}

static void evex512_store(dynarec_rv64_t* dyn, int ninst, int src, int tmp, int reg)
{
    /*
     * Changing VL does not erase src's physical lanes. Keep src unchanged and
     * extract into tmp; slidedown may read src indices above VL but below VLMAX.
     * Stores use VL4, VL4 and VL8, exactly matching the three backing pieces.
     */
    rvv_set_config(dyn, ninst, x1, VECTOR_SEW32, VECTOR_LMUL1, 4);
    evex512_address(dyn, ninst, XMMOFF(reg));
    VSE_V(src, x2, VECTOR_SEW32, VECTOR_UNMASKED, VECTOR_NFIELD1);

    VSLIDEDOWN_VI(tmp, src, 4, VECTOR_UNMASKED);
    evex512_address(dyn, ninst, YMMOFF(reg));
    VSE_V(tmp, x2, VECTOR_SEW32, VECTOR_UNMASKED, VECTOR_NFIELD1);

    rvv_set_config(dyn, ninst, x1, VECTOR_SEW32, VECTOR_LMUL1, 8);
    VSLIDEDOWN_VI(tmp, src, 8, VECTOR_UNMASKED);
    evex512_address(dyn, ninst, ZMMHI256OFF(reg));
    VSE_V(tmp, x2, VECTOR_SEW32, VECTOR_UNMASKED, VECTOR_NFIELD1);
}

uintptr_t dynarec64_EVEX512(dynarec_rv64_t* dyn, uintptr_t addr, uintptr_t ip, int ninst, vex_t vex, int* ok, int* need_epilog)
{
    (void)ip;
    (void)ok;
    (void)need_epilog;
    /*
     * cpuext.vlen is in BYTES: 64 bytes are required for sixteen e32 elements
     * at LMUL1. This emitter targets RVV 1.0, not the older THead vector ISA.
     * Check every supported-form condition before cache or emission effects.
     * Prefix mask/broadcast/R-prime/V-prime restrictions were checked by
     * FillVEXFromEVEX; rex.x additionally excludes high source-2 registers.
     */
    if (!cpuext.vector || cpuext.xtheadvector || cpuext.vlen < 64
        || !vex.evex || vex.l != 2 || vex.m != VEX_M_0F
        || vex.p != VEX_P_66 || vex.rex.w || vex.rex.x)
        return 0;
    if (PK(0) != 0xFE)
        return 0;
    uint8_t nextop = PK(1);
    if ((nextop & 0xC0) != 0xC0)
        return 0;

    // INST_NAME also needs rex when this source is compiled for pass3.
    rex_t rex = vex.rex;
    int gd = ((nextop >> 3) & 7) + (rex.r << 3);
    int ed = (nextop & 7) + (rex.b << 3);
    INST_NAME("VPADDD ZMM (RVV)");
#if STEP == 0
    /*
     * The analysis pass must not carry known-zero or cached SIMD assumptions
     * across these direct architectural-memory writes. Mark an opaque boundary.
     */
    dyn->insts[ninst].simd_opaque = 1;
    BARRIER(BARRIER_FLOAT);
#else
    /*
     * BARRIER is an analysis-only annotation in later passes. Explicitly emit
     * dirty-state stores and invalidate the old cache in every emission pass,
     * so preceding MOVD/SSE/AVX values reach memory and successors reload results.
     */
    fpu_purgecache(dyn, ninst, 0, x1, x2, x3);
#endif
    // Allocate after purging: that operation can reset cache/scratch bookkeeping.
    int left = vpu_get_scratch(dyn);
    int right = vpu_get_scratch(dyn);
    int tmp = vpu_get_scratch(dyn);
    /*
     * Finish both loads before any store so arbitrary guest operand aliases
     * are safe. dst and tmp are distinct, as required by vslideup.
     */
    evex512_load(dyn, ninst, left, tmp, vex.v);
    evex512_load(dyn, ninst, right, tmp, ed);
    /*
     * The second load leaves VL=16/e32/m1. This is the actual native arithmetic:
     * sixteen wrapping 32-bit adds, with no x86 flag changes and no C helper.
     */
    VADD_VV(left, left, right, VECTOR_UNMASKED);
    evex512_store(dyn, ninst, left, tmp, gd);
    // addr started at FE; account for FE + register ModRM, not the prefix again.
    return addr + 2;
}

uintptr_t dynarec64_AVX(dynarec_rv64_t* dyn, uintptr_t addr, uintptr_t ip, int ninst, vex_t vex, int* ok, int* need_epilog)
{
    (void)ip;
    (void)need_epilog;

    uint8_t opcode = PK(0);
    rex_t rex = vex.rex;

    uintptr_t retaddr = 0;
    if ((vex.m == VEX_M_0F) && (vex.p == VEX_P_NONE)) {
        if (cpuext.vector && cpuext.vlen >= 32) {
            uintptr_t vaddr = addr;
            retaddr = dynarec64_AVX_0F_vector(dyn, addr, ip, ninst, vex, ok, need_epilog);
            if (!retaddr) {
                addr = vaddr;
                BARRIER(BARRIER_FLOAT);
            }
        }
        if (!retaddr) simd_sync_upper(dyn, ninst, x1, 0);
        addr = retaddr ? retaddr : dynarec64_AVX_0F(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F) && (vex.p == VEX_P_66)) {
        if (cpuext.vector && cpuext.vlen >= 32) {
            uintptr_t vaddr = addr;
            retaddr = dynarec64_AVX_66_0F_vector(dyn, addr, ip, ninst, vex, ok, need_epilog);
            if (!retaddr) {
                addr = vaddr;
                BARRIER(BARRIER_FLOAT);
            }
        }
        if (!retaddr) simd_sync_upper(dyn, ninst, x1, 0);
        addr = retaddr ? retaddr : dynarec64_AVX_66_0F(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F) && (vex.p == VEX_P_F2)) {
        if (cpuext.vector && cpuext.vlen >= 32) {
            uintptr_t vaddr = addr;
            retaddr = dynarec64_AVX_F2_0F_vector(dyn, addr, ip, ninst, vex, ok, need_epilog);
            if (!retaddr) {
                addr = vaddr;
                BARRIER(BARRIER_FLOAT);
            }
        }
        if (!retaddr) simd_sync_upper(dyn, ninst, x1, 0);
        addr = retaddr ? retaddr : dynarec64_AVX_F2_0F(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F) && (vex.p == VEX_P_F3)) {
        if (cpuext.vector && cpuext.vlen >= 32) {
            uintptr_t vaddr = addr;
            retaddr = dynarec64_AVX_F3_0F_vector(dyn, addr, ip, ninst, vex, ok, need_epilog);
            if (!retaddr) {
                addr = vaddr;
                BARRIER(BARRIER_FLOAT);
            }
        }
        if (!retaddr) simd_sync_upper(dyn, ninst, x1, 0);
        addr = retaddr ? retaddr : dynarec64_AVX_F3_0F(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F38) && (vex.p == VEX_P_66)) {
        if (cpuext.vector && cpuext.vlen >= 32) {
            uintptr_t vaddr = addr;
            retaddr = dynarec64_AVX_66_0F38_vector(dyn, addr, ip, ninst, vex, ok, need_epilog);
            if (!retaddr) {
                addr = vaddr;
                BARRIER(BARRIER_FLOAT);
            }
        }
        if (!retaddr) simd_sync_upper(dyn, ninst, x1, 0);
        addr = retaddr ? retaddr : dynarec64_AVX_66_0F38(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F38) && (vex.p == VEX_P_NONE)) {
        simd_sync_upper(dyn, ninst, x1, 0);
        addr = dynarec64_AVX_0F38(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F38) && (vex.p == VEX_P_F2)) {
        simd_sync_upper(dyn, ninst, x1, 0);
        addr = dynarec64_AVX_F2_0F38(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F38) && (vex.p == VEX_P_F3)) {
        simd_sync_upper(dyn, ninst, x1, 0);
        addr = dynarec64_AVX_F3_0F38(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F3A) && (vex.p == VEX_P_66)) {
        if (cpuext.vector && cpuext.vlen >= 32) {
            uintptr_t vaddr = addr;
            retaddr = dynarec64_AVX_66_0F3A_vector(dyn, addr, ip, ninst, vex, ok, need_epilog);
            if (!retaddr) {
                addr = vaddr;
                BARRIER(BARRIER_FLOAT);
            }
        }
        if (!retaddr) simd_sync_upper(dyn, ninst, x1, 0);
        addr = retaddr ? retaddr : dynarec64_AVX_66_0F3A(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F3A) && (vex.p == VEX_P_F2)) {
        simd_sync_upper(dyn, ninst, x1, 0);
        addr = dynarec64_AVX_F2_0F3A(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else {
        DEFAULT;
    }

    if ((*ok == -1) && (BOX64ENV(dynarec_log) >= LOG_INFO || (dyn->need_dump && dyn->need_dump != 3) || BOX64ENV(dynarec_missing))) {
        if (!dyn->size || BOX64ENV(dynarec_log) > LOG_INFO || (dyn->need_dump && dyn->need_dump != 3))
            dynarec_log(LOG_NONE, "  Dynarec unimplemented VEX opcode size %d prefix %s map %s opcode %02X\n", 128 << vex.l, avx_prefix_string(vex.p), avx_map_string(vex.m), opcode);
    }
    return addr;
}

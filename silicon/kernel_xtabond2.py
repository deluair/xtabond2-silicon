"""Pure raw ARM64 + 128-bit NEON machine-code emitter for xtabond2-silicon.

Emits a standalone, ad-hoc signed macOS ARM64 Mach-O executable (`dist/xtabond2_arm64`,
<= 64 KiB, zero clang/as/ld/codesign, zero libc/libm imports, direct XNU svc #0x80)
implementing:
  - Arellano & Bond (1991) 1-Step & 2-Step Difference GMM
  - Blundell & Bond (1998) 1-Step & 2-Step System GMM
  - Roodman (2009) lag-truncation & instrument-collapsing sweeps (8 specs in one run)
  - Windmeijer (2005) finite-sample corrected 2-step VCE
  - Fast-path NEON Cholesky SPD inverse with automatic NEON Cyclic Jacobi
    Moore-Penrose pseudoinverse fallback for rank-deficient weighting matrices
  - Hansen J overidentification test (with instrument count, S1/S2 rank & df)
  - Arellano-Bond AR(1) and AR(2) serial correlation z-statistics (1-step & 2-step)
  - Hardened input validation (overflow-checked size, bounds, duplicate/NaN/singularity
    guards, checked SYS_mmap) and 17-digit NaN/Inf-safe scientific output.
"""

from __future__ import annotations

import pathlib

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    SYS_EXIT,
    SYS_MUNMAP,
    SYS_WRITE,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_u64_subroutine,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_BIN = REPO_ROOT / "dist" / "xtabond2_arm64"

MAGIC_U64 = 0x3130303032425458  # "XTB20001" little-endian
SPEC_OUT_SIZE = 3584  # 0xE00 bytes per SpecOut slot

# Context header slot byte offsets at [x19 + off] (all < 512 bytes)
CTX_G = 0
CTX_T = 8
CTX_P = 16
CTX_KEXOG = 24
CTX_NOBS = 32
CTX_GT = 40
CTX_LMAXP = 48
CTX_KMAXP = 56
CTX_IS_SYS = 64
CTX_MAX_L = 72
CTX_COLLAPSE = 80
CTX_NDIFF_GMM = 88
CTX_NLEV_GMM = 96
CTX_K = 104
CTX_L = 112
CTX_KPAD = 120
CTX_LPAD = 128
CTX_NDIFF_TOT = 136
CTX_NLEV_TOT = 144
CTX_NFIRMS_ACT = 152
CTX_S1_RANK = 160
CTX_S2_RANK = 168
CTX_SPEC_IDX = 176
# Buffer pointers (offsets 184..504)
CTX_YPRES = 184
CTX_EOK = 192
CTX_YGRID = 200
CTX_XGRID = 208
CTX_DIFF_TS = 216
CTX_LEV_TS = 224
CTX_DIFF_OFF = 232
CTX_LEV_VALID = 240
CTX_YI = 248
CTX_EI = 256
CTX_XI = 264
CTX_ZI = 272
CTX_HZI = 280
CTX_S1 = 288
CTX_W1 = 296
CTX_S2 = 304
CTX_W2 = 312
CTX_JWORK = 320
CTX_JVT = 328
CTX_JEIG = 336
CTX_ZY = 344
CTX_ZE2 = 352
CTX_WVEC = 360
CTX_UTMP = 368
CTX_ZEWE1 = 376
CTX_ZEWE2 = 384
CTX_ZX = 392
CTX_WZX = 400
CTX_DINNER = 408
CTX_BMAT = 416
CTX_BINV = 424
CTX_V1 = 432
CTX_V2 = 440
CTX_VW = 448
CTX_DMAT = 456
CTX_TMPKK = 464
CTX_A1P = 472
CTX_A2P = 480
CTX_A1S2 = 488
CTX_U = 496
CTX_VTMP = 504
CTX_WX1 = 512
CTX_WX2 = 520
CTX_RESULTS = 528
CTX_B1PAD = 536
CTX_B2PAD = 544
CTX_JSCALE = 552
CTX_HEADER_BYTES = 560  # 16-byte aligned

# SpecOut field byte offsets
SO_SPEC_IDX = 0
SO_N_DIFF = 8
SO_N_LEV = 16
SO_N_FIRMS = 24
SO_K = 32
SO_L = 40
SO_S1_RANK = 48
SO_S2_RANK = 56
SO_DF = 64
SO_HANSEN_J = 72
SO_AR1_1 = 80
SO_AR2_1 = 88
SO_AR1_2 = 96
SO_AR2_2 = 104
SO_B1 = 128
SO_SE1 = 768
SO_B2 = 1408
SO_SE2_UNC = 2048
SO_SE2_WC = 2688


def emit_isb(asm: Arm64Asm) -> None:
    asm.emit(0xD5033FDF)


def emit_mrs_cntvct(asm: Arm64Asm, rd: int) -> None:
    asm.emit(0xD53BE040 | (rd & 0x1F))


def emit_mrs_cntfrq(asm: Arm64Asm, rd: int) -> None:
    asm.emit(0xD53BE000 | (rd & 0x1F))


def emit_write_cstr(asm: Arm64Asm) -> None:
    """_write_cstr(x0=ptr): write null-terminated ASCII string to fd 1. Clobbers x0-x4, x16."""
    asm.label("_write_cstr")
    asm.mov(1, 0)
    asm.movz(2, 0)
    asm.label("_wc_len")
    asm.ldrb_reg(3, 1, 2)
    asm.cbz(3, "_wc_go")
    asm.add_imm(2, 2, 1)
    asm.b("_wc_len")
    asm.label("_wc_go")
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.ret()


def emit_streq(asm: Arm64Asm) -> None:
    """_streq(x0=s1, x1=s2) -> x0=1 if equal else 0. Clobbers x0-x4."""
    asm.label("_streq")
    asm.movz(2, 0)
    asm.label("_streq_lp")
    asm.ldrb_reg(3, 0, 2)
    asm.ldrb_reg(4, 1, 2)
    asm.cmp_w(3, 4)
    asm.b_cond("ne", "_streq_no")
    asm.cbz(3, "_streq_yes")
    asm.add_imm(2, 2, 1)
    asm.b("_streq_lp")
    asm.label("_streq_yes")
    asm.movz(0, 1)
    asm.ret()
    asm.label("_streq_no")
    asm.movz(0, 0)
    asm.ret()


def emit_print_f64_17_subroutine(asm: Arm64Asm) -> None:
    """Emit _print_f64_17(d0): 17-significant-digit scientific format with nan/inf/-inf guards.

    Formats `[-]d.dddddddddddddddde±dd` (or `±ddd`) to stdout via raw SYS_write.
    Preserves x19-x28, d8-d15, FP, LR. Clobbers x0-x16, d0-d5.
    """
    asm.add_rodata("_str_nan", b"nan", align=4)
    asm.add_rodata("_str_inf", b"inf", align=4)
    asm.add_rodata("_str_ninf", b"-inf", align=4)
    asm.add_rodata("_str_zero_sci", b"0.0000000000000000e+00", align=4)
    asm.add_f64_const("_p17_1e16", 1e16)
    asm.add_f64_const("_p17_1em16", 1e-16)
    asm.add_f64_const("_p17_1e8", 1e8)
    asm.add_f64_const("_p17_1em8", 1e-8)
    asm.add_f64_const("_p17_1e4", 1e4)
    asm.add_f64_const("_p17_1em4", 1e-4)
    asm.add_f64_const("_p17_1e2", 1e2)
    asm.add_f64_const("_p17_1em2", 1e-2)
    asm.add_f64_const("_p17_10", 10.0)
    asm.add_f64_const("_p17_1", 1.0)
    asm.add_f64_const("_p17_0p1", 0.1)
    asm.add_f64_const("_p17_0p5", 0.5)

    asm.label("_print_f64_17")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)  # exp bits
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("ne", "_p17_finite")

    # NaN or +/-Inf
    asm.ubfx(11, 9, 0, 52)
    asm.cbnz(11, "_p17_nan")
    asm.lsr_imm(12, 9, 63)
    asm.cbnz(12, "_p17_ninf")
    asm.movz(0, 1)
    asm.adr(1, "_str_inf")
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b("_p17_ret")

    asm.label("_p17_ninf")
    asm.movz(0, 1)
    asm.adr(1, "_str_ninf")
    asm.movz(2, 4)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b("_p17_ret")

    asm.label("_p17_nan")
    asm.movz(0, 1)
    asm.adr(1, "_str_nan")
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b("_p17_ret")

    asm.label("_p17_finite")
    # Check +/- 0.0
    asm.ubfx(11, 9, 0, 63)
    asm.cbnz(11, "_p17_nonzero")
    asm.movz(0, 1)
    asm.adr(1, "_str_zero_sci")
    asm.movz(2, 22)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b("_p17_ret")

    asm.label("_p17_nonzero")
    # x13 = sign flag (0 or 1), make d0 positive
    asm.lsr_imm(13, 9, 63)
    asm.cbz(13, "_p17_pos")
    asm.fneg_d(0, 0)
    asm.label("_p17_pos")

    # Normalize d0 into [1.0, 10.0), tracking signed base-10 exponent in x10
    asm.movz(10, 0)

    # Scale down while d0 >= 1e16, 1e8, 1e4, 1e2, 10.0
    for lbl_hi, lbl_inv, step, tag in [
        ("_p17_1e16", "_p17_1em16", 16, "d16"),
        ("_p17_1e8", "_p17_1em8", 8, "d8"),
        ("_p17_1e4", "_p17_1em4", 4, "d4"),
        ("_p17_1e2", "_p17_1em2", 2, "d2"),
        ("_p17_10", "_p17_0p1", 1, "d1"),
    ]:
        asm.ldr_d_lit(1, lbl_hi)
        asm.ldr_d_lit(2, lbl_inv)
        asm.label(f"_p17_lp_{tag}")
        asm.fcmp_d(0, 1)
        asm.b_cond("lt", f"_p17_dn_{tag}")
        asm.fmul_d(0, 0, 2)
        asm.add_imm(10, 10, step)
        asm.b(f"_p17_lp_{tag}")
        asm.label(f"_p17_dn_{tag}")

    # Scale up while d0 < 1e-16, 1e-8, 1e-4, 1e-2, 1.0
    for lbl_lo, lbl_mul, step, tag in [
        ("_p17_1em16", "_p17_1e16", 16, "u16"),
        ("_p17_1em8", "_p17_1e8", 8, "u8"),
        ("_p17_1em4", "_p17_1e4", 4, "u4"),
        ("_p17_1em2", "_p17_1e2", 2, "u2"),
        ("_p17_1", "_p17_10", 1, "u1"),
    ]:
        asm.ldr_d_lit(1, lbl_lo)
        asm.ldr_d_lit(2, lbl_mul)
        asm.label(f"_p17_lp_{tag}")
        asm.fcmp_d(0, 1)
        asm.b_cond("ge", f"_p17_dn_{tag}")
        asm.fmul_d(0, 0, 2)
        asm.sub_imm(10, 10, step)
        asm.b(f"_p17_lp_{tag}")
        asm.label(f"_p17_dn_{tag}")

    # Scaled 17-digit mantissa: x11 = floor(d0 * 1e16 + 0.5)
    asm.ldr_d_lit(1, "_p17_1e16")
    asm.ldr_d_lit(2, "_p17_0p5")
    asm.fmadd_d(0, 0, 1, 2)
    asm.fcvtzs_x_d(11, 0)

    # Carry check: if x11 >= 10^17, x11 = 10^16, exp += 1
    asm.mov_imm64(12, 100_000_000_000_000_000)
    asm.cmp(11, 12)
    asm.b_cond("lt", "_p17_no_carry")
    asm.mov_imm64(11, 10_000_000_000_000_000)
    asm.add_imm(10, 10, 1)
    asm.label("_p17_no_carry")

    # Format into stack buffer [SP+16..SP+63] (nonzero imm avoids `mov x*, sp` alias)
    asm.add_imm(14, SP, 16)  # write cursor x14
    asm.cbz(13, "_p17_skip_sign")
    asm.movz(7, 45)  # '-'
    asm.strb_post(7, 14, 1)
    asm.label("_p17_skip_sign")

    # Leading digit = x11 / 10^16, frac16 = x11 % 10^16
    asm.mov_imm64(12, 10_000_000_000_000_000)
    asm.udiv(6, 11, 12)
    asm.msub(11, 6, 12, 11)
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 14, 1)
    asm.movz(7, 46)  # '.'
    asm.strb_post(7, 14, 1)

    # Fill 16 fractional digits backwards from x14 + 15 down to x14
    asm.add_imm(15, 14, 16)
    asm.movz(8, 16)
    asm.movz(5, 10)
    asm.label("_p17_frac_lp")
    asm.udiv(6, 11, 5)
    asm.msub(7, 6, 5, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(15, 15, 1)
    asm.strb(7, 15, 0)
    asm.mov(11, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_p17_frac_lp")
    asm.add_imm(14, 14, 16)

    # 'e' and sign of exponent x10
    asm.movz(7, 101)  # 'e'
    asm.strb_post(7, 14, 1)
    asm.cmp_imm(10, 0)
    asm.b_cond("lt", "_p17_exp_neg")
    asm.movz(7, 43)  # '+'
    asm.strb_post(7, 14, 1)
    asm.b("_p17_exp_abs")
    asm.label("_p17_exp_neg")
    asm.movz(7, 45)  # '-'
    asm.strb_post(7, 14, 1)
    asm.neg(10, 10)
    asm.label("_p17_exp_abs")

    # Exponent digits: 2 digits if < 100 else 3 digits
    asm.movz(5, 10)
    asm.cmp_imm(10, 100)
    asm.b_cond("lt", "_p17_exp2")
    asm.movz(12, 100)
    asm.udiv(6, 10, 12)
    asm.msub(10, 6, 12, 10)
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 14, 1)
    asm.label("_p17_exp2")
    asm.udiv(6, 10, 5)
    asm.msub(7, 6, 5, 10)
    asm.add_imm(6, 6, 48)
    asm.add_imm(7, 7, 48)
    asm.strb_post(6, 14, 1)
    asm.strb_post(7, 14, 1)

    # SYS_write(1, SP+16, x14 - (SP+16))
    asm.add_imm(1, SP, 16)
    asm.sub(2, 14, 1)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.label("_p17_ret")
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_f64_6_subroutine(asm: Arm64Asm) -> None:
    """Emit _print_f64_6(d0): print non-negative FP64 with 6 decimal places (for COMPUTE_MS)."""
    asm.add_f64_const("_p6_1e6", 1_000_000.0)
    asm.label("_print_f64_6")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)
    asm.ldr_d_lit(1, "_p6_1e6")
    asm.ldr_d_lit(2, "_p17_0p5")
    asm.fmadd_d(0, 0, 1, 2)
    asm.fcvtzs_x_d(10, 0)
    asm.mov_imm64(13, 1_000_000)
    asm.udiv(11, 10, 13)
    asm.msub(12, 11, 13, 10)
    asm.add_imm(14, SP, 63)
    asm.movz(15, 10)
    asm.movz(8, 6)
    asm.label("_p6_frac")
    asm.udiv(6, 12, 15)
    asm.msub(7, 6, 15, 12)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(12, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_p6_frac")
    asm.movz(7, 46)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.label("_p6_int")
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, "_p6_int")
    asm.add_imm(2, SP, 63)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_neon_primitives(asm: Arm64Asm) -> None:
    """Emit all leaf 128-bit NEON FP64 linear-algebra subroutines.

    Preserves x19-x28, d8-d15, FP, LR. Clobbers x0-x17, v0-v7, v16-v23.
    """
    # 1) _neon_zero(x0=ptr, x1=n_bytes) — movi.2d zero-idiom + 64B bottom-tested loop
    asm.label("_neon_zero")
    asm.movi_2d_zero(0)
    asm.subs_imm(1, 1, 64)
    asm.b_cond("lo", "_nz_rem")
    asm.label("_nz_64")
    asm.stp_q_post(0, 0, 0, 32)
    asm.stp_q_post(0, 0, 0, 32)
    asm.subs_imm(1, 1, 64)
    asm.b_cond("hs", "_nz_64")
    asm.label("_nz_rem")
    asm.adds_imm(1, 1, 64)
    asm.b_cond("eq", "_nz_done")
    asm.cmp_imm(1, 32)
    asm.b_cond("lo", "_nz_16")
    asm.stp_q_post(0, 0, 0, 32)
    asm.subs_imm(1, 1, 32)
    asm.b_cond("eq", "_nz_done")
    asm.label("_nz_16")
    asm.cmp_imm(1, 16)
    asm.b_cond("lo", "_nz_1")
    asm.str_q_post(0, 0, 16)
    asm.subs_imm(1, 1, 16)
    asm.b_cond("eq", "_nz_done")
    asm.label("_nz_1")
    asm.movz(2, 0)
    asm.label("_nz_1_lp")
    asm.strb_post(2, 0, 1)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_nz_1_lp")
    asm.label("_nz_done")
    asm.ret()

    # 2) _neon_axpy(x0=dst, x1=src, x2=n_pad, d0=alpha) [n_pad even, 8-wide by-element FMLA]
    asm.label("_neon_axpy")
    asm.fmov_d(4, 0)  # d4 = alpha (0-cycle rename on Apple Silicon; avoids dup.2d)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("lo", "_nax_rem")
    asm.label("_nax_8")
    asm.ldp_q(0, 1, 0, 0)
    asm.ldp_q(6, 7, 0, 32)
    asm.ldp_q_post(2, 3, 1, 32)
    asm.ldp_q_post(16, 17, 1, 32)
    asm.fmla_2d_elem(0, 2, 4, 0)
    asm.fmla_2d_elem(1, 3, 4, 0)
    asm.fmla_2d_elem(6, 16, 4, 0)
    asm.fmla_2d_elem(7, 17, 4, 0)
    asm.stp_q_post(0, 1, 0, 32)
    asm.stp_q_post(6, 7, 0, 32)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("hs", "_nax_8")
    asm.label("_nax_rem")
    asm.adds_imm(2, 2, 8)
    asm.b_cond("eq", "_nax_done")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_nax_2")
    asm.ldp_q(0, 1, 0, 0)
    asm.ldp_q_post(2, 3, 1, 32)
    asm.fmla_2d_elem(0, 2, 4, 0)
    asm.fmla_2d_elem(1, 3, 4, 0)
    asm.stp_q_post(0, 1, 0, 32)
    asm.subs_imm(2, 2, 4)
    asm.b_cond("eq", "_nax_done")
    asm.label("_nax_2")
    asm.ldr_q(0, 0, 0)
    asm.ldr_q(2, 1, 0)
    asm.fmla_2d_elem(0, 2, 4, 0)
    asm.str_q(0, 0, 0)
    asm.label("_nax_done")
    asm.ret()

    # 3) _neon_dot(x0=a, x1=b, x2=n_pad) -> d0 [n_pad even, 8-wide 4-acc movi.2d zero-idiom]
    asm.label("_neon_dot")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("lo", "_ndt_small")
    asm.movi_2d_zero(16)
    asm.movi_2d_zero(17)
    asm.label("_ndt_8")
    asm.ldp_q_post(2, 3, 0, 32)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.ldp_q_post(6, 7, 0, 32)
    asm.ldp_q_post(18, 19, 1, 32)
    asm.fmla_2d(16, 6, 18)
    asm.fmla_2d(17, 7, 19)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("hs", "_ndt_8")
    asm.adds_imm(2, 2, 8)
    asm.b_cond("eq", "_ndt_fin4")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_ndt_2_4acc")
    asm.ldp_q_post(2, 3, 0, 32)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.subs_imm(2, 2, 4)
    asm.b_cond("eq", "_ndt_fin4")
    asm.label("_ndt_2_4acc")
    asm.ldr_q(2, 0, 0)
    asm.ldr_q(4, 1, 0)
    asm.fmla_2d(0, 2, 4)
    asm.label("_ndt_fin4")
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(16, 16, 17)
    asm.fadd_2d(0, 0, 16)
    asm.faddp_d(0, 0)
    asm.ret()
    asm.label("_ndt_small")
    asm.adds_imm(2, 2, 8)
    asm.b_cond("eq", "_ndt_fin2")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_ndt_2_2acc")
    asm.ldp_q_post(2, 3, 0, 32)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.subs_imm(2, 2, 4)
    asm.b_cond("eq", "_ndt_fin2")
    asm.label("_ndt_2_2acc")
    asm.ldr_q(2, 0, 0)
    asm.ldr_q(4, 1, 0)
    asm.fmla_2d(0, 2, 4)
    asm.label("_ndt_fin2")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.ret()

    # 4) _neon_givens_rows(x0=rp, x1=rq, x2=stride, d0=c, d1=s) [stride % 4 == 0]
    asm.label("_neon_givens_rows")
    asm.cbz(2, "_ngr_done")
    asm.dup_2d_elem0(4, 0)  # vc
    asm.dup_2d_elem0(5, 1)  # vs
    asm.label("_ngr_4")
    asm.ldp_q(0, 1, 0, 0)
    asm.ldp_q(2, 3, 1, 0)
    asm.fmul_2d(6, 4, 0)
    asm.fmls_2d(6, 5, 2)
    asm.fmul_2d(7, 5, 0)
    asm.fmla_2d(7, 4, 2)
    asm.fmul_2d(16, 4, 1)
    asm.fmls_2d(16, 5, 3)
    asm.fmul_2d(17, 5, 1)
    asm.fmla_2d(17, 4, 3)
    asm.stp_q_post(6, 16, 0, 32)
    asm.stp_q_post(7, 17, 1, 32)
    asm.subs_imm(2, 2, 4)
    asm.b_cond("ne", "_ngr_4")
    asm.label("_ngr_done")
    asm.ret()

    # 5) _neon_syrk_2x4(x0=C, x1=A, x2=N, x3=L, x4=L_pad) [L_pad % 4 == 0]
    # 2x4 Register-Blocked NEON FP64 SYRK: 8 Q accumulators (v16..v23 = 16 FP64 lanes),
    # movi.2d zero-idioms, by-element fmla.2d (zero dup.2d), hoisted column ptr, bottom-tested loop
    asm.label("_neon_syrk_2x4")
    asm.lsl_imm(5, 4, 3)  # x5 = stride_bytes = L_pad * 8
    asm.movz(6, 0)  # x6 = i

    asm.label("_syrk_i")
    asm.cmp(6, 3)
    asm.b_cond("hs", "_syrk_mirror")
    asm.add_imm(7, 6, 1)  # x7 = i1
    asm.cmp(7, 3)
    asm.csel(7, 7, 6, "lo")

    # j = i & ~3
    asm.movz(8, 3)
    asm.neg(8, 8)
    asm.sub_imm(8, 8, 1)  # ~3 = -4
    asm.and_reg(8, 6, 8)  # x8 = j

    asm.label("_syrk_j")
    asm.cmp(8, 4)
    asm.b_cond("hs", "_syrk_i_next")

    asm.add_imm(9, 8, 8)
    asm.cmp(9, 4)
    asm.b_cond("hi", "_syrk_j4")

    # --- 2x4 block (8 cols = 4 Q vectors per row, 8 Q accumulators v16..v23) ---
    for vr in range(16, 24):
        asm.movi_2d_zero(vr)

    asm.cbz(2, "_syrk_r8_done")
    asm.add(10, 1, 6, shift_lsl=3)  # x10 = row + i*8 (16B-aligned since i is even & L_pad%4==0)
    asm.add(12, 1, 8, shift_lsl=3)  # x12 = row + j*8 (hoisted!)
    asm.mov(11, 2)  # x11 = r counter
    asm.label("_syrk_r8")
    asm.ldr_q(0, 10, 0)  # v0 = {row[i], row[i+1]} in a single 128-bit load!
    asm.ldp_q(2, 3, 12, 0)
    asm.ldp_q(4, 5, 12, 32)
    asm.fmla_2d_elem(16, 2, 0, 0)
    asm.fmla_2d_elem(17, 3, 0, 0)
    asm.fmla_2d_elem(18, 4, 0, 0)
    asm.fmla_2d_elem(19, 5, 0, 0)
    asm.fmla_2d_elem(20, 2, 0, 1)
    asm.fmla_2d_elem(21, 3, 0, 1)
    asm.fmla_2d_elem(22, 4, 0, 1)
    asm.fmla_2d_elem(23, 5, 0, 1)
    asm.add(10, 10, 5)
    asm.add(12, 12, 5)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_syrk_r8")

    asm.label("_syrk_r8_done")
    # C[i, j..j+7] += v16..v19
    asm.mul(12, 6, 5)
    asm.add(12, 0, 12)
    asm.add(12, 12, 8, shift_lsl=3)
    asm.ldp_q(2, 3, 12, 0)
    asm.ldp_q(4, 5, 12, 32)
    asm.fadd_2d(2, 2, 16)
    asm.fadd_2d(3, 3, 17)
    asm.fadd_2d(4, 4, 18)
    asm.fadd_2d(5, 5, 19)
    asm.stp_q(2, 3, 12, 0)
    asm.stp_q(4, 5, 12, 32)

    # If i + 1 < L: C[i1, j..j+7] += v20..v23
    asm.cmp(6, 7)
    asm.b_cond("eq", "_syrk_j8_next")
    asm.add(12, 12, 5)
    asm.ldp_q(2, 3, 12, 0)
    asm.ldp_q(4, 5, 12, 32)
    asm.fadd_2d(2, 2, 20)
    asm.fadd_2d(3, 3, 21)
    asm.fadd_2d(4, 4, 22)
    asm.fadd_2d(5, 5, 23)
    asm.stp_q(2, 3, 12, 0)
    asm.stp_q(4, 5, 12, 32)

    asm.label("_syrk_j8_next")
    asm.add_imm(8, 8, 8)
    asm.b("_syrk_j")

    # --- 2x2 tail block (4 cols = 2 Q vectors per row, 4 Q accumulators v16..v19) ---
    asm.label("_syrk_j4")
    for vr in range(16, 20):
        asm.movi_2d_zero(vr)
    asm.cbz(2, "_syrk_r4_done")
    asm.add(10, 1, 6, shift_lsl=3)
    asm.add(12, 1, 8, shift_lsl=3)
    asm.mov(11, 2)
    asm.label("_syrk_r4")
    asm.ldr_q(0, 10, 0)
    asm.ldp_q(2, 3, 12, 0)
    asm.fmla_2d_elem(16, 2, 0, 0)
    asm.fmla_2d_elem(17, 3, 0, 0)
    asm.fmla_2d_elem(18, 2, 0, 1)
    asm.fmla_2d_elem(19, 3, 0, 1)
    asm.add(10, 10, 5)
    asm.add(12, 12, 5)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_syrk_r4")

    asm.label("_syrk_r4_done")
    asm.mul(12, 6, 5)
    asm.add(12, 0, 12)
    asm.add(12, 12, 8, shift_lsl=3)
    asm.ldp_q(2, 3, 12, 0)
    asm.fadd_2d(2, 2, 16)
    asm.fadd_2d(3, 3, 17)
    asm.stp_q(2, 3, 12, 0)
    asm.cmp(6, 7)
    asm.b_cond("eq", "_syrk_i_next")
    asm.add(12, 12, 5)
    asm.ldp_q(2, 3, 12, 0)
    asm.fadd_2d(2, 2, 18)
    asm.fadd_2d(3, 3, 19)
    asm.stp_q(2, 3, 12, 0)

    asm.label("_syrk_i_next")
    asm.add_imm(6, 6, 2)
    asm.b("_syrk_i")

    # Mirror upper triangle into lower triangle and zero padding cols L..L_pad-1
    asm.label("_syrk_mirror")
    asm.movz(6, 0)
    asm.movi_2d_zero(7)  # d7 = 0.0
    asm.mov(12, 0)  # &C[i, 0]
    asm.label("_syrk_mi")
    asm.cmp(6, 3)
    asm.b_cond("hs", "_syrk_done")
    asm.cbz(6, "_syrk_mz")
    asm.movz(8, 0)
    asm.mov(13, 0)  # &C[j, 0]
    asm.label("_syrk_mj")
    asm.ldr_d_reg_lsl3(0, 13, 6)  # C[j, i]
    asm.str_d_reg_lsl3(0, 12, 8)  # C[i, j]
    asm.add(13, 13, 5)
    asm.add_imm(8, 8, 1)
    asm.cmp(8, 6)
    asm.b_cond("lo", "_syrk_mj")
    asm.label("_syrk_mz")
    asm.mov(8, 3)
    asm.label("_syrk_mz_lp")
    asm.cmp(8, 4)
    asm.b_cond("hs", "_syrk_mi_next")
    asm.str_d_reg_lsl3(7, 12, 8)
    asm.add_imm(8, 8, 1)
    asm.b("_syrk_mz_lp")
    asm.label("_syrk_mi_next")
    asm.add(12, 12, 5)
    asm.add_imm(6, 6, 1)
    asm.b("_syrk_mi")

    asm.label("_syrk_done")
    asm.ret()


def emit_sym_pinv_subroutine(asm: Arm64Asm) -> None:
    """Emit _sym_pinv(x0=A_in, x1=A_pinv, x2=n, x3=stride) -> x0=rank (or -1 on failure).

    Uses scratch buffers CTX_JWORK, CTX_JVT, CTX_JEIG, CTX_JSCALE from [x19].
    Scale-invariant diagonal equilibration A_eq = D A D with fast-path NEON Cholesky
    SPD inverse verified by pivot guard (diag > 1e-12) and condition bound
    (tr(A_eq^{-1}) * n < 1e12), falling back to NEON Cyclic Jacobi Moore-Penrose
    pseudoinverse (rcond = 1e-12) with explicit convergence verification.
    Returns numerical rank >= 0, or -1 on non-finite input or Jacobi non-convergence.
    Preserves x19-x28, d8-d15, FP, LR.
    """
    asm.add_f64_const("_sp_1em12", 1e-12)
    asm.add_f64_const("_sp_1e12", 1e12)
    asm.add_f64_const("_sp_1em15", 1e-15)
    asm.add_f64_const("_sp_1em16", 1e-16)
    asm.add_f64_const("_sp_2p0", 2.0)

    asm.label("_sym_pinv")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 19, SP, -16)
    asm.sub_imm(SP, SP, 64)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)
    asm.stp_d(12, 13, SP, 32)
    asm.stp_d(14, 15, SP, 48)

    asm.mov(20, 0)  # x20 = A_in
    asm.mov(21, 1)  # x21 = A_pinv
    asm.mov(22, 2)  # x22 = n
    asm.mov(23, 3)  # x23 = stride
    asm.lsl_imm(24, 23, 3)  # x24 = stride_bytes
    asm.ldr(25, 19, CTX_JWORK)  # x25 = A_work
    asm.ldr(26, 19, CTX_JVT)  # x26 = V_T

    # Compute equilibration vector s[i] = 1/sqrt(|A_in[i,i]|) (0 if A_in[i,i]==0) in CTX_JSCALE
    asm.ldr(13, 19, CTX_JSCALE)
    asm.ldr_d_lit(8, "_p17_1")
    asm.movi_2d_zero(10)  # d10 = 0.0
    asm.movz(14, 1)  # x14 = all_pos_diag
    asm.movz(15, 0)  # x15 = any_nonzero
    asm.movz(9, 0)  # i
    asm.label("_sp_scale_lp")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_sp_scale_done")
    asm.mul(10, 9, 24)
    asm.add(10, 20, 10)
    asm.ldr_d_reg_lsl3(0, 10, 9)
    asm.fmov_x_d(11, 0)
    asm.ubfx(11, 11, 52, 11)
    asm.cmp_imm(11, 0x7FF)
    asm.b_cond("eq", "_sp_fail")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_sp_sc_pos")
    asm.b_cond("eq", "_sp_sc_zero")
    # Negative diagonal: s[i] = 1/sqrt(-d), force Jacobi path
    asm.fneg_d(0, 0)
    asm.fsqrt_d(0, 0)
    asm.fdiv_d(0, 8, 0)
    asm.str_d_reg_lsl3(0, 13, 9)
    asm.movz(14, 0)
    asm.movz(15, 1)
    asm.b("_sp_sc_nx")
    asm.label("_sp_sc_zero")
    asm.str_d_reg_lsl3(10, 13, 9)
    asm.movz(14, 0)
    asm.b("_sp_sc_nx")
    asm.label("_sp_sc_pos")
    asm.fsqrt_d(0, 0)
    asm.fdiv_d(0, 8, 0)
    asm.str_d_reg_lsl3(0, 13, 9)
    asm.movz(15, 1)
    asm.label("_sp_sc_nx")
    asm.add_imm(9, 9, 1)
    asm.b("_sp_scale_lp")

    asm.label("_sp_scale_done")
    asm.cbnz(15, "_sp_check_chol")
    # Zero matrix -> rank 0
    asm.mov(0, 21)
    asm.mul(1, 22, 24)
    asm.bl("_neon_zero")
    asm.movz(0, 0)
    asm.b("_sp_epilogue")

    asm.label("_sp_check_chol")
    asm.cbz(14, "_sp_jacobi_fallback")

    # ---- Fast-path Cholesky L L' on equilibrated unit-diagonal matrix A_eq = D A D ----
    asm.ldr_d_lit(9, "_sp_1em12")  # d9 = chol_tol = 1e-12
    asm.movz(27, 0)  # x27 = i

    asm.label("_sp_chol_i")
    asm.cmp(27, 22)
    asm.b_cond("hs", "_sp_chol_inv")
    asm.mul(10, 27, 24)
    asm.add(28, 25, 10)  # x28 = li = &A_work[i, 0]
    asm.mov(0, 28)
    asm.mov(1, 24)
    asm.bl("_neon_zero")

    asm.ldr(13, 19, CTX_JSCALE)
    asm.ldr_d_reg_lsl3(8, 13, 27)  # d8 = s[i]
    # _neon_dot clobbers only x0-x2 and v0-v7/v16-v19, preserving x13-x15, x27-x28, d8-d9.
    asm.movz(15, 0)  # x15 = j
    asm.label("_sp_chol_j")
    asm.cmp(15, 27)
    asm.b_cond("hs", "_sp_chol_diag")
    asm.mul(10, 15, 24)
    asm.add(14, 25, 10)  # x14 = lj = &A_work[j, 0]
    # dot = _neon_dot(li, lj, (j + 1) & ~1); since li[j]==0, extra lane if j odd is 0
    asm.mov(0, 28)
    asm.mov(1, 14)
    asm.add_imm(2, 15, 1)
    asm.movz(3, 1)
    asm.neg(3, 3)
    asm.sub_imm(3, 3, 1)  # ~1 = -2
    asm.and_reg(2, 2, 3)
    asm.bl("_neon_dot")  # d0 = dot
    # sym_val = 0.5 * (A_in[i, j] + A_in[j, i]) * s[i] * s[j]
    asm.mul(10, 27, 24)
    asm.add(10, 20, 10)
    asm.ldr_d_reg_lsl3(1, 10, 15)
    asm.mul(10, 15, 24)
    asm.add(10, 20, 10)
    asm.ldr_d_reg_lsl3(2, 10, 27)
    asm.fadd_d(1, 1, 2)
    asm.ldr_d_lit(3, "_p17_0p5")
    asm.fmul_d(1, 1, 3)
    asm.fmov_x_d(11, 1)
    asm.ubfx(11, 11, 52, 11)
    asm.cmp_imm(11, 0x7FF)
    asm.b_cond("eq", "_sp_fail")
    asm.ldr_d_reg_lsl3(2, 13, 15)  # s[j]
    asm.fmul_d(1, 1, 8)
    asm.fmul_d(1, 1, 2)
    asm.fsub_d(1, 1, 0)
    asm.ldr_d_reg_lsl3(2, 14, 15)  # lj[j]
    asm.fdiv_d(1, 1, 2)
    asm.str_d_reg_lsl3(1, 28, 15)  # li[j] = sum / lj[j]
    asm.add_imm(15, 15, 1)
    asm.b("_sp_chol_j")

    asm.label("_sp_chol_diag")
    asm.mov(0, 28)
    asm.mov(1, 28)
    asm.add_imm(2, 27, 1)
    asm.movz(3, 1)
    asm.neg(3, 3)
    asm.sub_imm(3, 3, 1)
    asm.and_reg(2, 2, 3)
    asm.bl("_neon_dot")  # d0 = sum_{k<i} li[k]^2
    asm.ldr_d_lit(1, "_p17_1")
    asm.fsub_d(1, 1, 0)  # d1 = 1.0 - ddot
    # Check finite and diag > chol_tol (d9 = 1e-12)
    asm.fmov_x_d(11, 1)
    asm.ubfx(11, 11, 52, 11)
    asm.cmp_imm(11, 0x7FF)
    asm.b_cond("eq", "_sp_jacobi_fallback")
    asm.fcmp_d(1, 9)
    asm.b_cond("le", "_sp_jacobi_fallback")
    asm.fsqrt_d(1, 1)
    asm.str_d_reg_lsl3(1, 28, 27)
    asm.add_imm(27, 27, 1)
    asm.b("_sp_chol_i")

    # ---- Cholesky succeeded: compute M = L^{-1} in V_T (x26) then A_eq^{-1} = M' M ----
    asm.label("_sp_chol_inv")
    asm.mov(0, 26)
    asm.mul(1, 22, 24)
    asm.bl("_neon_zero")
    asm.movz(27, 0)  # i
    asm.label("_sp_minv_i")
    asm.cmp(27, 22)
    asm.b_cond("hs", "_sp_chol_syrk")
    asm.mul(10, 27, 24)
    asm.add(28, 25, 10)  # li = &A_work[i, 0]
    asm.add(14, 26, 10)  # mi = &V_T[i, 0]
    asm.ldr_d_lit(10, "_p17_1")
    asm.ldr_d_reg_lsl3(11, 28, 27)
    asm.fdiv_d(10, 10, 11)  # d10 = inv_d = 1 / li[i]

    asm.movz(15, 0)  # k = 0..i-1
    asm.label("_sp_minv_k")
    asm.cmp(15, 27)
    asm.b_cond("hs", "_sp_minv_diag")
    asm.ldr_d_reg_lsl3(0, 28, 15)
    asm.fmul_d(0, 0, 10)
    asm.fneg_d(0, 0)  # d0 = -li[k] * inv_d
    asm.mov(0, 14)  # dst = mi
    asm.mul(1, 15, 24)
    asm.add(1, 26, 1)  # src = &V_T[k, 0]
    asm.add_imm(2, 15, 2)
    asm.movz(3, 1)
    asm.neg(3, 3)
    asm.sub_imm(3, 3, 1)
    asm.and_reg(2, 2, 3)  # (k + 2) & ~1
    asm.bl("_neon_axpy")  # clobbers only x0-x2, v0-v7, v16-v17
    asm.add_imm(15, 15, 1)
    asm.b("_sp_minv_k")

    asm.label("_sp_minv_diag")
    asm.str_d_reg_lsl3(10, 14, 27)
    asm.add_imm(27, 27, 1)
    asm.b("_sp_minv_i")

    asm.label("_sp_chol_syrk")
    asm.mov(0, 21)
    asm.mul(1, 22, 24)
    asm.bl("_neon_zero")
    asm.mov(0, 21)  # C = A_pinv
    asm.mov(1, 26)  # A = V_T (= L^{-1})
    asm.mov(2, 22)  # N = n
    asm.mov(3, 22)  # L = n
    asm.mov(4, 23)  # L_pad = stride
    asm.bl("_neon_syrk_2x4")

    # Unified rank guard: tr(A_eq^{-1}) * n < 1e12 => lambda_min(A_eq) > 1e-12 * lambda_max(A_eq)
    asm.movi_2d_zero(0)  # tr_inv = 0.0
    asm.movz(9, 0)
    asm.label("_sp_tr_lp")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_sp_tr_chk")
    asm.mul(10, 9, 24)
    asm.add(10, 21, 10)
    asm.ldr_d_reg_lsl3(1, 10, 9)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(9, 9, 1)
    asm.b("_sp_tr_lp")

    asm.label("_sp_tr_chk")
    asm.fmov_x_d(11, 0)
    asm.ubfx(11, 11, 52, 11)
    asm.cmp_imm(11, 0x7FF)
    asm.b_cond("eq", "_sp_jacobi_fallback")
    asm.ucvtf_d_x(1, 22)
    asm.fmul_d(0, 0, 1)
    asm.ldr_d_lit(2, "_sp_1e12")
    asm.fcmp_d(0, 2)
    asm.b_cond("hs", "_sp_jacobi_fallback")

    # Unscale A_pinv = D A_eq^{-1} D
    asm.ldr(13, 19, CTX_JSCALE)
    asm.movz(9, 0)
    asm.label("_sp_cus_i")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_sp_chol_ret")
    asm.ldr_d_reg_lsl3(8, 13, 9)  # s[i]
    asm.mul(10, 9, 24)
    asm.add(10, 21, 10)
    asm.movz(11, 0)
    asm.label("_sp_cus_j")
    asm.cmp(11, 22)
    asm.b_cond("hs", "_sp_cus_in")
    asm.ldr_d_reg_lsl3(0, 10, 11)
    asm.ldr_d_reg_lsl3(1, 13, 11)
    asm.fmul_d(1, 8, 1)
    asm.fmul_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_sp_cus_j")
    asm.label("_sp_cus_in")
    asm.add_imm(9, 9, 1)
    asm.b("_sp_cus_i")

    asm.label("_sp_chol_ret")
    asm.mov(0, 22)  # return rank = n
    asm.b("_sp_epilogue")

    # ---- Fallback: NEON Cyclic Jacobi Symmetric Eigendecomposition on A_eq = D A D ----
    asm.label("_sp_jacobi_fallback")
    asm.mov(0, 25)
    asm.mul(1, 22, 24)
    asm.bl("_neon_zero")
    asm.mov(0, 26)
    asm.mul(1, 22, 24)
    asm.bl("_neon_zero")

    asm.ldr(16, 19, CTX_JSCALE)
    asm.ldr_d_lit(15, "_p17_1")
    asm.ldr_d_lit(14, "_p17_0p5")
    asm.movi_2d_zero(8)  # d8 = scale_eq = max_i |A_work[i, i]|
    asm.movz(9, 0)  # i
    asm.label("_sp_jinit_i")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_sp_jinit_done")
    asm.ldr_d_reg_lsl3(13, 16, 9)  # d13 = s[i]
    asm.mul(10, 9, 24)
    asm.add(11, 25, 10)  # A_work[i]
    asm.add(12, 26, 10)  # V_T[i]
    asm.str_d_reg_lsl3(15, 12, 9)  # V_T[i,i] = 1.0
    asm.add(13, 20, 10)  # A_in[i]
    asm.movz(14, 0)  # j
    asm.label("_sp_jinit_j")
    asm.cmp(14, 22)
    asm.b_cond("hs", "_sp_jinit_in")
    asm.ldr_d_reg_lsl3(0, 13, 14)
    asm.mul(15, 14, 24)
    asm.add(15, 20, 15)
    asm.ldr_d_reg_lsl3(1, 15, 9)
    asm.fadd_d(0, 0, 1)
    asm.fmul_d(0, 0, 14)
    asm.fmov_x_d(15, 0)
    asm.ubfx(15, 15, 52, 11)
    asm.cmp_imm(15, 0x7FF)
    asm.b_cond("eq", "_sp_fail")
    asm.ldr_d_reg_lsl3(1, 16, 14)  # s[j]
    asm.fmul_d(0, 0, 13)
    asm.fmul_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 11, 14)
    asm.add_imm(14, 14, 1)
    asm.b("_sp_jinit_j")
    asm.label("_sp_jinit_in")
    asm.ldr_d_reg_lsl3(0, 11, 9)
    asm.fabs_d(0, 0)
    asm.fcmp_d(0, 8)
    asm.b_cond("le", "_sp_jinit_nx")
    asm.fmov_d(8, 0)
    asm.label("_sp_jinit_nx")
    asm.add_imm(9, 9, 1)
    asm.b("_sp_jinit_i")

    asm.label("_sp_jinit_done")
    asm.ldr_d_lit(9, "_sp_1em15")
    asm.fmul_d(9, 9, 8)  # d9 = stop_tol = 1e-15 * scale_eq
    asm.ldr_d_lit(10, "_sp_1em16")
    asm.fmul_d(10, 10, 8)  # d10 = skip_tol = 1e-16 * scale_eq

    asm.movz(15, 60)  # x15 = remaining sweeps; reaching 0 without convergence fails cleanly
    asm.label("_sp_jsweep")
    asm.cbz(15, "_sp_fail")
    asm.movi_2d_zero(11)  # d11 = max_off = 0.0
    asm.movz(27, 0)  # p
    asm.label("_sp_jp")
    asm.cmp(27, 22)
    asm.b_cond("hs", "_sp_jsweep_chk")
    asm.add_imm(28, 27, 1)  # q
    asm.label("_sp_jq")
    asm.cmp(28, 22)
    asm.b_cond("hs", "_sp_jp_next")

    asm.mul(10, 27, 24)
    asm.add(11, 25, 10)  # rp = &A_work[p, 0]
    asm.ldr_d_reg_lsl3(12, 11, 28)  # d12 = apq
    asm.fabs_d(0, 12)
    asm.fcmp_d(0, 11)
    asm.b_cond("le", "_sp_jmo_ok")
    asm.fmov_d(11, 0)
    asm.label("_sp_jmo_ok")
    asm.fcmp_d(0, 10)
    asm.b_cond("le", "_sp_jq_next")

    # Compute Rutishauser Givens (c in d13, s in d14, t in d15)
    asm.mul(10, 28, 24)
    asm.add(12, 25, 10)  # rq = &A_work[q, 0]
    asm.ldr_d_reg_lsl3(0, 11, 27)  # app
    asm.ldr_d_reg_lsl3(1, 12, 28)  # aqq
    asm.fsub_d(2, 1, 0)  # aqq - app
    asm.ldr_d_lit(3, "_sp_2p0")
    asm.fmul_d(3, 3, 12)  # 2 * apq
    asm.fdiv_d(2, 2, 3)  # d2 = tau
    asm.fabs_d(3, 2)  # |tau|
    asm.ldr_d_lit(4, "_p17_1")
    asm.fmadd_d(5, 2, 2, 4)  # 1 + tau^2
    asm.fsqrt_d(5, 5)
    asm.fadd_d(3, 3, 5)  # |tau| + sqrt(1 + tau^2)
    asm.fdiv_d(15, 4, 3)  # |t|
    asm.fcmp_d_zero(2)
    asm.b_cond("ge", "_sp_jt_pos")
    asm.fneg_d(15, 15)
    asm.label("_sp_jt_pos")
    asm.fmadd_d(5, 15, 15, 4)  # 1 + t^2
    asm.fsqrt_d(5, 5)
    asm.fdiv_d(13, 4, 5)  # d13 = c
    asm.fmul_d(14, 15, 13)  # d14 = s

    # Compute updated diagonal entries app' = app - t*apq, aqq' = aqq + t*apq and save on stack
    asm.fmsub_d(0, 15, 12, 0)
    asm.fmadd_d(1, 15, 12, 1)
    asm.sub_imm(SP, SP, 16)
    asm.stp_d(0, 1, SP, 0)

    # Rotate rows p and q of A_work using NEON
    asm.mov(0, 11)
    asm.mov(1, 12)
    asm.mov(2, 23)
    asm.fmov_d(0, 13)
    asm.fmov_d(1, 14)
    asm.bl("_neon_givens_rows")  # touches x0-x2, v0-v7, v16-v17

    # Mirror rows p and q back to columns p and q of A_work
    asm.mul(10, 27, 24)
    asm.add(11, 25, 10)  # rp
    asm.mul(10, 28, 24)
    asm.add(12, 25, 10)  # rq
    asm.movz(9, 0)
    asm.mov(13, 25)  # row k ptr
    asm.label("_sp_jmir")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_sp_jmir_done")
    asm.ldr_d_reg_lsl3(0, 11, 9)
    asm.ldr_d_reg_lsl3(1, 12, 9)
    asm.str_d_reg_lsl3(0, 13, 27)
    asm.str_d_reg_lsl3(1, 13, 28)
    asm.add(13, 13, 24)
    asm.add_imm(9, 9, 1)
    asm.b("_sp_jmir")

    asm.label("_sp_jmir_done")
    asm.ldp_d(0, 1, SP, 0)
    asm.add_imm(SP, SP, 16)
    asm.movi_2d_zero(2)
    asm.str_d_reg_lsl3(0, 11, 27)
    asm.str_d_reg_lsl3(1, 12, 28)
    asm.str_d_reg_lsl3(2, 11, 28)
    asm.str_d_reg_lsl3(2, 12, 27)

    # Rotate rows p and q of V_T using NEON
    asm.mul(10, 27, 24)
    asm.add(0, 26, 10)
    asm.mul(10, 28, 24)
    asm.add(1, 26, 10)
    asm.mov(2, 23)
    asm.fmov_d(0, 13)
    asm.fmov_d(1, 14)
    asm.bl("_neon_givens_rows")

    asm.label("_sp_jq_next")
    asm.add_imm(28, 28, 1)
    asm.b("_sp_jq")
    asm.label("_sp_jp_next")
    asm.add_imm(27, 27, 1)
    asm.b("_sp_jp")

    asm.label("_sp_jsweep_chk")
    asm.fcmp_d(11, 9)
    asm.b_cond("le", "_sp_jdone")
    asm.sub_imm(15, 15, 1)
    asm.b("_sp_jsweep")

    # Extract eigenvalues, threshold at 1e-12 * max_abs_eig, reconstruct A_pinv = sum inv_ev * vj vj'
    asm.label("_sp_jdone")
    asm.ldr(14, 19, CTX_JEIG)
    asm.movi_2d_zero(8)  # max_eig
    asm.movz(9, 0)
    asm.label("_sp_jeig_lp")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_sp_jeig_thr")
    asm.mul(10, 9, 24)
    asm.add(10, 25, 10)
    asm.ldr_d_reg_lsl3(0, 10, 9)
    asm.str_d_reg_lsl3(0, 14, 9)
    asm.fabs_d(0, 0)
    asm.fcmp_d(0, 8)
    asm.b_cond("le", "_sp_jeig_nx")
    asm.fmov_d(8, 0)
    asm.label("_sp_jeig_nx")
    asm.add_imm(9, 9, 1)
    asm.b("_sp_jeig_lp")

    asm.label("_sp_jeig_thr")
    asm.ldr_d_lit(9, "_sp_1em12")
    asm.fmul_d(9, 9, 8)  # thresh
    asm.ldr_d_lit(10, "_p17_1")
    asm.movi_2d_zero(11)
    asm.movz(15, 0)  # rank counter
    asm.movz(9, 0)
    asm.label("_sp_jinv_lp")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_sp_jrecon")
    asm.ldr_d_reg_lsl3(0, 14, 9)
    asm.fcmp_d(0, 9)
    asm.b_cond("le", "_sp_jinv_zero")
    asm.fdiv_d(0, 10, 0)
    asm.str_d_reg_lsl3(0, 14, 9)
    asm.add_imm(15, 15, 1)
    asm.b("_sp_jinv_nx")
    asm.label("_sp_jinv_zero")
    asm.str_d_reg_lsl3(11, 14, 9)
    asm.label("_sp_jinv_nx")
    asm.add_imm(9, 9, 1)
    asm.b("_sp_jinv_lp")

    asm.label("_sp_jrecon")
    # x15 holds rank across _neon_zero and _neon_axpy (which clobber only x0-x2).
    asm.mov(0, 21)
    asm.mul(1, 22, 24)
    asm.bl("_neon_zero")
    asm.movz(27, 0)  # j
    asm.label("_sp_jr_j")
    asm.cmp(27, 22)
    asm.b_cond("hs", "_sp_jr_padzero")
    asm.ldr_d_reg_lsl3(12, 14, 27)  # inv_ev
    asm.fcmp_d_zero(12)
    asm.b_cond("eq", "_sp_jr_jn")
    asm.mul(10, 27, 24)
    asm.add(13, 26, 10)  # vj = &V_T[j, 0]
    asm.movz(28, 0)  # r
    asm.label("_sp_jr_r")
    asm.cmp(28, 22)
    asm.b_cond("hs", "_sp_jr_jn")
    asm.ldr_d_reg_lsl3(0, 13, 28)
    asm.fmul_d(0, 0, 12)  # d0 = inv_ev * vj[r]
    asm.mul(0, 28, 24)
    asm.add(0, 21, 0)
    asm.mov(1, 13)
    asm.mov(2, 23)
    asm.bl("_neon_axpy")
    asm.add_imm(28, 28, 1)
    asm.b("_sp_jr_r")
    asm.label("_sp_jr_jn")
    asm.add_imm(27, 27, 1)
    asm.b("_sp_jr_j")

    # Unscale A_pinv = D A_eq^+ D and zero padding columns n..stride-1 (preserving x15 = rank)
    asm.label("_sp_jr_padzero")
    asm.ldr(13, 19, CTX_JSCALE)
    asm.movi_2d_zero(2)
    asm.movz(9, 0)
    asm.label("_sp_jpz_r")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_sp_jret")
    asm.ldr_d_reg_lsl3(8, 13, 9)  # s[r]
    asm.mul(10, 9, 24)
    asm.add(10, 21, 10)
    asm.movz(11, 0)
    asm.label("_sp_jus_c")
    asm.cmp(11, 22)
    asm.b_cond("hs", "_sp_jpz_c")
    asm.ldr_d_reg_lsl3(0, 10, 11)
    asm.ldr_d_reg_lsl3(1, 13, 11)
    asm.fmul_d(1, 8, 1)
    asm.fmul_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_sp_jus_c")
    asm.label("_sp_jpz_c")
    asm.cmp(11, 23)
    asm.b_cond("hs", "_sp_jpz_rn")
    asm.str_d_reg_lsl3(2, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_sp_jpz_c")
    asm.label("_sp_jpz_rn")
    asm.add_imm(9, 9, 1)
    asm.b("_sp_jpz_r")

    asm.label("_sp_jret")
    asm.mov(0, 15)  # return rank
    asm.b("_sp_epilogue")

    asm.label("_sp_fail")
    asm.movn(0, 0)  # return -1 (non-finite or Jacobi non-convergence)

    asm.label("_sp_epilogue")
    asm.ldp_d(8, 9, SP, 0)
    asm.ldp_d(10, 11, SP, 16)
    asm.ldp_d(12, 13, SP, 32)
    asm.ldp_d(14, 15, SP, 48)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(28, 19, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_inline_axpy_pad4(asm: Arm64Asm, alpha_v: int, tag: str) -> None:
    """Inline NEON axpy for n_pad positive multiple of 4 (x0=dst, x1=src, x2=n_pad, alpha in v[alpha_v][0]).

    Clobbers ONLY x0-x2 and v0-v3, v6-v7, v16-v17 (never touches alpha_v or x3-x28).
    """
    assert alpha_v not in (0, 1, 2, 3, 6, 7, 16, 17)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("lo", f"_iax_{tag}_t4")
    asm.label(f"_iax_{tag}_lp8")
    asm.ldp_q(0, 1, 0, 0)
    asm.ldp_q(6, 7, 0, 32)
    asm.ldp_q_post(2, 3, 1, 32)
    asm.ldp_q_post(16, 17, 1, 32)
    asm.fmla_2d_elem(0, 2, alpha_v, 0)
    asm.fmla_2d_elem(1, 3, alpha_v, 0)
    asm.fmla_2d_elem(6, 16, alpha_v, 0)
    asm.fmla_2d_elem(7, 17, alpha_v, 0)
    asm.stp_q_post(0, 1, 0, 32)
    asm.stp_q_post(6, 7, 0, 32)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("hs", f"_iax_{tag}_lp8")
    asm.label(f"_iax_{tag}_t4")
    asm.adds_imm(2, 2, 8)
    asm.b_cond("eq", f"_iax_{tag}_dn")
    asm.ldp_q(0, 1, 0, 0)
    asm.ldp_q(2, 3, 1, 0)
    asm.fmla_2d_elem(0, 2, alpha_v, 0)
    asm.fmla_2d_elem(1, 3, alpha_v, 0)
    asm.stp_q(0, 1, 0, 0)
    asm.label(f"_iax_{tag}_dn")


def emit_inline_dot_pad4(asm: Arm64Asm, tag: str) -> None:
    """Inline NEON dot for n_pad positive multiple of 4 (x0=a, x1=b, x2=n_pad) -> d0.

    Matches _neon_dot bit-for-bit reduction order. Clobbers ONLY x0-x2 and v0-v7, v16-v19.
    """
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("lo", f"_idt_{tag}_s4")
    asm.movi_2d_zero(16)
    asm.movi_2d_zero(17)
    asm.label(f"_idt_{tag}_lp8")
    asm.ldp_q_post(2, 3, 0, 32)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.ldp_q_post(6, 7, 0, 32)
    asm.ldp_q_post(18, 19, 1, 32)
    asm.fmla_2d(16, 6, 18)
    asm.fmla_2d(17, 7, 19)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("hs", f"_idt_{tag}_lp8")
    asm.adds_imm(2, 2, 8)
    asm.b_cond("eq", f"_idt_{tag}_f4")
    asm.ldp_q(2, 3, 0, 0)
    asm.ldp_q(4, 5, 1, 0)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.label(f"_idt_{tag}_f4")
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(16, 16, 17)
    asm.fadd_2d(0, 0, 16)
    asm.faddp_d(0, 0)
    asm.b(f"_idt_{tag}_dn")
    asm.label(f"_idt_{tag}_s4")
    asm.ldp_q(2, 3, 0, 0)
    asm.ldp_q(4, 5, 1, 0)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.label(f"_idt_{tag}_dn")


def emit_assemble_firm_subroutine(asm: Arm64Asm) -> None:
    """Emit _assemble_firm(x0=g) -> x0=nr, x1=nd, x2=nl.

    Reads panel grids and active spec parameters from [x19], populates diff_ts, lev_ts,
    y_i, X_i, Z_i for firm g. Preserves x19-x28, d8-d15, FP, LR.
    """
    asm.label("_assemble_firm")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 19, SP, -16)

    asm.mov(20, 0)  # x20 = g
    asm.ldr(21, 19, CTX_T)  # x21 = T (4 <= T <= 32)
    asm.ldr(22, 19, CTX_P)  # x22 = P (1 <= P <= 4)
    asm.ldr(23, 19, CTX_KEXOG)  # x23 = K_exog (1 <= K_exog <= 64)

    # Base pointers for firm g
    asm.mul(9, 20, 21)  # g * T
    asm.ldr(24, 19, CTX_YPRES)
    asm.add(24, 24, 9)  # x24 = yp
    asm.ldr(25, 19, CTX_EOK)
    asm.add(25, 25, 9)  # x25 = eo
    asm.ldr(26, 19, CTX_YGRID)
    asm.add(26, 26, 9, shift_lsl=3)  # x26 = yg
    asm.mul(10, 9, 23)  # g * T * K_exog
    asm.ldr(27, 19, CTX_XGRID)
    asm.add(27, 27, 10, shift_lsl=3)  # x27 = Xg

    # Clear lev_valid[0..align16(T)-1] in 1-2 Q stores (T <= 32, buffer is align16(T) >= 16)
    asm.ldr(28, 19, CTX_LEV_VALID)
    asm.movi_2d_zero(0)
    asm.str_q(0, 28, 0)
    asm.cmp_imm(21, 16)
    asm.b_cond("ls", "_af_lv_fill")
    asm.str_q(0, 28, 16)

    # Compute lev_valid[P..T-1] (guaranteed P < T since T >= P + 2)
    asm.label("_af_lv_fill")
    asm.movz(13, 1)
    asm.mov(9, 22)  # t = P..T-1
    asm.label("_af_lv_t")
    asm.ldrb_reg(10, 25, 9)  # eo[t]
    asm.cbz(10, "_af_lv_tn")
    asm.movz(11, 0)  # j = 0..P
    asm.label("_af_lv_j")
    asm.sub(12, 9, 11)
    asm.ldrb_reg(10, 24, 12)  # yp[t - j]
    asm.cbz(10, "_af_lv_tn")
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 22)
    asm.b_cond("ls", "_af_lv_j")
    asm.strb_reg(13, 28, 9)
    asm.label("_af_lv_tn")
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 21)
    asm.b_cond("lo", "_af_lv_t")

    # Build diff_ts (nd in x14) and lev_ts (nl in x15)
    asm.ldr(12, 19, CTX_DIFF_TS)
    asm.movz(14, 0)  # nd
    asm.add_imm(9, 22, 1)  # t = P+1..T-1 (guaranteed < T since T >= P + 2)
    asm.label("_af_dts_lp")
    asm.ldrb_reg(10, 28, 9)
    asm.cbz(10, "_af_dts_n")
    asm.sub_imm(11, 9, 1)
    asm.ldrb_reg(10, 28, 11)
    asm.cbz(10, "_af_dts_n")
    asm.str_w_reg_lsl2(9, 12, 14)
    asm.add_imm(14, 14, 1)
    asm.label("_af_dts_n")
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 21)
    asm.b_cond("lo", "_af_dts_lp")

    asm.movz(15, 0)  # nl
    asm.ldr(10, 19, CTX_IS_SYS)
    asm.cbz(10, "_af_check_nr")
    asm.ldr(13, 19, CTX_LEV_TS)
    asm.mov(9, 22)  # t = P..T-1
    asm.label("_af_lts_lp")
    asm.ldrb_reg(10, 28, 9)
    asm.cbz(10, "_af_lts_n")
    asm.str_w_reg_lsl2(9, 13, 15)
    asm.add_imm(15, 15, 1)
    asm.label("_af_lts_n")
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 21)
    asm.b_cond("lo", "_af_lts_lp")

    asm.label("_af_check_nr")
    asm.add(16, 14, 15)  # nr = nd + nl
    asm.cbnz(16, "_af_zero_xz")
    asm.movz(0, 0)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.b("_af_ret")

    # Zero X_i[nr * K_pad] and Z_i[nr * L_pad]
    asm.label("_af_zero_xz")
    asm.sub_imm(SP, SP, 32)
    asm.stp(14, 15, SP, 0)
    asm.str(16, SP, 16)

    asm.ldr(0, 19, CTX_XI)
    asm.ldr(1, 19, CTX_KPAD)
    asm.mul(1, 1, 16)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_neon_zero")

    asm.ldr(0, 19, CTX_ZI)
    asm.ldr(1, 19, CTX_LPAD)
    asm.mul(1, 1, 16)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_neon_zero")

    # Hoist row-loop invariants once for both diff and level rows
    asm.ldr(0, 19, CTX_YI)
    asm.ldr(2, 19, CTX_KPAD)
    asm.lsl_imm(2, 2, 3)  # x2 = K_pad * 8
    asm.ldr(3, 19, CTX_LPAD)
    asm.lsl_imm(3, 3, 3)  # x3 = L_pad * 8
    asm.ldr(11, 19, CTX_XI)  # x11 = xr (running ptr)
    asm.ldr(12, 19, CTX_ZI)  # x12 = zr (running ptr)
    asm.ldr(6, 19, CTX_COLLAPSE)  # x6 = collapse
    asm.lsl_imm(25, 23, 3)  # x25 = K_exog * 8 (reuse x25; eo no longer needed)

    # Fill diff rows idx = 0..nd-1
    asm.ldr(14, SP, 0)  # nd
    asm.cbz(14, "_af_lev_rows")
    asm.ldr(1, 19, CTX_DIFF_TS)
    asm.ldr(4, 19, CTX_NDIFF_GMM)
    asm.ldr(9, 19, CTX_NLEV_GMM)
    asm.add(4, 4, 9)  # x4 = iv_off
    asm.ldr(5, 19, CTX_MAX_L)
    asm.ldr(7, 19, CTX_DIFF_OFF)
    asm.movz(20, 0)  # reuse x20 = idx
    asm.label("_af_diff_row")
    asm.ldr_w_reg_lsl2(21, 1, 20)  # reuse x21 = t

    # y_i[idx] = yg[t] - yg[t-1]
    asm.ldr_d_reg_lsl3(0, 26, 21)
    asm.sub_imm(9, 21, 1)
    asm.ldr_d_reg_lsl3(1, 26, 9)
    asm.fsub_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 0, 20)

    # AR lags j = 1..P (P >= 1): xr[j-1] = yg[t-j] - yg[t-j-1]
    asm.movz(9, 1)
    asm.label("_af_dar")
    asm.sub(10, 21, 9)
    asm.ldr_d_reg_lsl3(0, 26, 10)
    asm.sub_imm(10, 10, 1)
    asm.ldr_d_reg_lsl3(1, 26, 10)
    asm.fsub_d(0, 0, 1)
    asm.sub_imm(10, 9, 1)
    asm.str_d_reg_lsl3(0, 11, 10)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 22)
    asm.b_cond("ls", "_af_dar")

    # Exogenous diffs c = 0..K_exog-1 -> xr[P+c] & zr[iv_off+c] (2-wide NEON + 1-double tail)
    asm.mul(10, 21, 25)  # t * K_exog * 8
    asm.add(15, 27, 10)  # xt = &Xg[t, 0]
    asm.sub(16, 15, 25)  # xtm1 = &Xg[t-1, 0]
    asm.add(17, 11, 22, shift_lsl=3)  # &xr[P]
    asm.add(28, 12, 4, shift_lsl=3)   # &zr[iv_off]
    asm.subs_imm(9, 23, 2)
    asm.b_cond("lo", "_af_dex_tail")
    asm.label("_af_dex_2")
    asm.ldr_q_post(0, 15, 16)
    asm.ldr_q_post(1, 16, 16)
    asm.fsub_2d(0, 0, 1)
    asm.str_q_post(0, 17, 16)
    asm.str_q_post(0, 28, 16)
    asm.subs_imm(9, 9, 2)
    asm.b_cond("hs", "_af_dex_2")
    asm.label("_af_dex_tail")
    asm.adds_imm(9, 9, 2)
    asm.b_cond("eq", "_af_dgmm")
    asm.ldr_d(0, 15, 0)
    asm.ldr_d(1, 16, 0)
    asm.fsub_d(0, 0, 1)
    asm.str_d(0, 17, 0)
    asm.str_d(0, 28, 0)

    # Diff GMM instruments: lag = 2..min(t, max_l) (guaranteed >= 2 since t >= P+1 >= 2 and max_l >= 2)
    asm.label("_af_dgmm")
    asm.cmp(21, 5)
    asm.csel(15, 21, 5, "lo")  # x15 = lim_l = min(t, max_l)
    asm.cbnz(6, "_af_dgmm_col")
    asm.ldr_w_reg_lsl2(16, 7, 21)  # x16 = base_c = diff_off[t]
    asm.b("_af_dgmm_lp_init")
    asm.label("_af_dgmm_col")
    asm.movz(16, 0)  # base_c = 0 when collapsed

    asm.label("_af_dgmm_lp_init")
    asm.movz(9, 2)  # lag = 2
    asm.label("_af_dgmm_lp")
    asm.sub(10, 21, 9)  # t - lag
    asm.ldrb_reg(13, 24, 10)  # yp[t - lag]
    asm.cbz(13, "_af_dgmm_ln")
    asm.ldr_d_reg_lsl3(0, 26, 10)  # yg[t - lag]
    asm.sub_imm(13, 9, 2)
    asm.add(13, 16, 13)  # base_c + (lag - 2)
    asm.str_d_reg_lsl3(0, 12, 13)
    asm.label("_af_dgmm_ln")
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 15)
    asm.b_cond("ls", "_af_dgmm_lp")

    asm.add(11, 11, 2)  # xr += K_pad * 8
    asm.add(12, 12, 3)  # zr += L_pad * 8
    asm.add_imm(20, 20, 1)
    asm.cmp(20, 14)
    asm.b_cond("lo", "_af_diff_row")

    # Fill level rows jdx = 0..nl-1 (x11 & x12 seamlessly point at row nd!)
    asm.label("_af_lev_rows")
    asm.ldp(14, 15, SP, 0)  # nd, nl
    asm.cbz(15, "_af_done_rows")
    asm.ldr(1, 19, CTX_LEV_TS)
    asm.ldr(4, 19, CTX_NDIFF_GMM)
    asm.ldr(5, 19, CTX_NLEV_GMM)
    asm.add(5, 4, 5)
    asm.add(5, 5, 23)  # x5 = iv_off + K_exog
    asm.add(7, 22, 23)  # x7 = P + K_exog
    asm.ldr_d_lit(7, "_p17_1")  # d7 = 1.0 (hoisted!)
    asm.movz(20, 0)  # jdx
    asm.mov(28, 14)  # r = nd + jdx
    asm.label("_af_lev_row")
    asm.ldr_w_reg_lsl2(21, 1, 20)  # t

    # y_i[r] = yg[t]
    asm.ldr_d_reg_lsl3(0, 26, 21)
    asm.str_d_reg_lsl3(0, 0, 28)

    # AR lags j = 1..P: xr[j-1] = yg[t-j]
    asm.movz(9, 1)
    asm.label("_af_lar")
    asm.sub(10, 21, 9)
    asm.ldr_d_reg_lsl3(0, 26, 10)
    asm.sub_imm(10, 9, 1)
    asm.str_d_reg_lsl3(0, 11, 10)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 22)
    asm.b_cond("ls", "_af_lar")

    # Exogenous levels -> xr[P+c] (2-wide NEON + 1-double tail)
    asm.mul(10, 21, 25)
    asm.add(16, 27, 10)  # xt = &Xg[t, 0]
    asm.add(17, 11, 22, shift_lsl=3)  # &xr[P]
    asm.subs_imm(9, 23, 2)
    asm.b_cond("lo", "_af_lex_tail")
    asm.label("_af_lex_2")
    asm.ldr_q_post(0, 16, 16)
    asm.str_q_post(0, 17, 16)
    asm.subs_imm(9, 9, 2)
    asm.b_cond("hs", "_af_lex_2")
    asm.label("_af_lex_tail")
    asm.adds_imm(9, 9, 2)
    asm.b_cond("eq", "_af_lcons")
    asm.ldr_d(0, 16, 0)
    asm.str_d(0, 17, 0)

    # Constant 1.0 in xr[P + K_exog] and zr[iv_off + K_exog]
    asm.label("_af_lcons")
    asm.str_d_reg_lsl3(7, 11, 7)
    asm.str_d_reg_lsl3(7, 12, 5)

    # Level GMM instrument: if t >= 2 and yp[t-1] and yp[t-2]: yg[t-1] - yg[t-2]
    asm.cmp_imm(21, 2)
    asm.b_cond("lo", "_af_lev_next")
    asm.sub_imm(9, 21, 1)
    asm.ldrb_reg(10, 24, 9)
    asm.cbz(10, "_af_lev_next")
    asm.sub_imm(13, 21, 2)
    asm.ldrb_reg(10, 24, 13)
    asm.cbz(10, "_af_lev_next")
    asm.ldr_d_reg_lsl3(0, 26, 9)
    asm.ldr_d_reg_lsl3(1, 26, 13)
    asm.fsub_d(0, 0, 1)
    asm.mov(10, 4)  # n_diff_gmm
    asm.cbnz(6, "_af_lgmm_col")
    asm.add(10, 10, 13)  # n_diff_gmm + (t - 2)
    asm.label("_af_lgmm_col")
    asm.str_d_reg_lsl3(0, 12, 10)

    asm.label("_af_lev_next")
    asm.add(11, 11, 2)
    asm.add(12, 12, 3)
    asm.add_imm(28, 28, 1)
    asm.add_imm(20, 20, 1)
    asm.cmp(20, 15)
    asm.b_cond("lo", "_af_lev_row")

    asm.label("_af_done_rows")
    asm.ldp(1, 2, SP, 0)  # x1=nd, x2=nl
    asm.ldr(0, SP, 16)  # x0=nr
    asm.add_imm(SP, SP, 32)

    asm.label("_af_ret")
    asm.ldp_post(28, 19, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_run_spec_subroutine(asm: Arm64Asm) -> None:
    """Emit _run_spec(x0=spec_idx, x1=is_sys, x2=max_lag, x3=collapse, x4=out_ptr) -> x0=rc.

    Executes the full dynamic panel GMM estimator (Pass 1 -> 1-step -> Pass 2 -> S2 SYRK ->
    V1 & AR(1)/AR(2) -> 2-step -> Hansen J -> Pass 3 Windmeijer D & 2-step AR(1)/AR(2) -> V_W)
    using 128-bit NEON FP64 primitives.
    """
    asm.label("_run_spec")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 19, SP, -16)
    # Local stack frame (128 bytes):
    # [0..63]: saved d8-d15
    # [64]: out_ptr
    # [72]: ar1_num, [80]: ar1_d1, [88]: ar2_num, [96]: ar2_d1
    # [104]: nd, [112]: nl, [120]: f_act
    asm.sub_imm(SP, SP, 128)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)
    asm.stp_d(12, 13, SP, 32)
    asm.stp_d(14, 15, SP, 48)
    asm.str(4, SP, 64)  # out_ptr

    asm.str(0, 19, CTX_SPEC_IDX)
    asm.str(1, 19, CTX_IS_SYS)
    asm.str(3, 19, CTX_COLLAPSE)

    # max_l = (max_lag == 0 || max_lag > T - 1) ? (T - 1) : max_lag
    asm.ldr(9, 19, CTX_T)
    asm.sub_imm(10, 9, 1)  # T - 1
    asm.cbz(2, "_rs_ml_def")
    asm.cmp(2, 10)
    asm.b_cond("ls", "_rs_ml_ok")
    asm.label("_rs_ml_def")
    asm.mov(2, 10)
    asm.label("_rs_ml_ok")
    asm.cmp_imm(2, 2)
    asm.b_cond("hs", "_rs_ml_valid")
    asm.movz(0, 2)
    asm.b("_rs_epilogue")
    asm.label("_rs_ml_valid")
    asm.str(2, 19, CTX_MAX_L)

    # Compute n_diff_gmm, diff_off[], n_lev_gmm, K, L, K_pad, L_pad
    asm.ldr(11, 19, CTX_P)
    asm.cbz(3, "_rs_ndg_uncol")
    asm.sub_imm(12, 2, 1)  # collapse: max_l - 1
    asm.b("_rs_ndg_done")
    asm.label("_rs_ndg_uncol")
    asm.movz(12, 0)
    asm.ldr(13, 19, CTX_DIFF_OFF)
    asm.add_imm(14, 11, 1)  # t = P + 1
    asm.label("_rs_ndg_lp")
    asm.cmp(14, 9)
    asm.b_cond("hs", "_rs_ndg_done")
    asm.str_w_reg_lsl2(12, 13, 14)
    asm.cmp(14, 2)
    asm.csel(15, 14, 2, "lo")  # min(t, max_l)
    asm.sub_imm(15, 15, 1)
    asm.add(12, 12, 15)
    asm.add_imm(14, 14, 1)
    asm.b("_rs_ndg_lp")

    asm.label("_rs_ndg_done")
    asm.str(12, 19, CTX_NDIFF_GMM)

    # n_lev_gmm
    asm.movz(13, 0)
    asm.cbz(1, "_rs_nlg_done")
    asm.movz(13, 1)
    asm.cbnz(3, "_rs_nlg_done")
    asm.sub_imm(13, 9, 2)  # T - 2
    asm.label("_rs_nlg_done")
    asm.str(13, 19, CTX_NLEV_GMM)

    # K = P + K_exog + is_sys; L = n_diff_gmm + n_lev_gmm + K_exog + is_sys
    asm.ldr(14, 19, CTX_KEXOG)
    asm.add(20, 11, 14)
    asm.add(20, 20, 1)  # x20 = K
    asm.add(21, 12, 13)
    asm.add(21, 21, 14)
    asm.add(21, 21, 1)  # x21 = L

    # K_pad = (K + 3) & ~3, L_pad = (L + 3) & ~3
    asm.movz(15, 3)
    asm.neg(15, 15)
    asm.sub_imm(15, 15, 1)  # ~3 = -4
    asm.add_imm(22, 20, 3)
    asm.and_reg(22, 22, 15)  # x22 = K_pad
    asm.add_imm(23, 21, 3)
    asm.and_reg(23, 23, 15)  # x23 = L_pad

    # Defensive workspace bounds check: K_pad <= K_max_p and L_pad <= L_max_p
    asm.ldr(9, 19, CTX_KMAXP)
    asm.cmp(22, 9)
    asm.b_cond("hi", "_rs_err2")
    asm.ldr(9, 19, CTX_LMAXP)
    asm.cmp(23, 9)
    asm.b_cond("hi", "_rs_err2")

    asm.str(20, 19, CTX_K)
    asm.str(21, 19, CTX_L)
    asm.str(22, 19, CTX_KPAD)
    asm.str(23, 19, CTX_LPAD)

    # Zero S1[L*L_pad], ZX[L*K_pad], Zy[L_pad]
    asm.ldr(0, 19, CTX_S1)
    asm.mul(1, 21, 23)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_neon_zero")

    asm.ldr(0, 19, CTX_ZX)
    asm.mul(1, 21, 22)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_neon_zero")

    asm.ldr(0, 19, CTX_ZY)
    asm.lsl_imm(1, 23, 3)
    asm.bl("_neon_zero")

    asm.movz(9, 0)
    asm.str(9, 19, CTX_NDIFF_TOT)
    asm.str(9, 19, CTX_NLEV_TOT)
    asm.str(9, 19, CTX_NFIRMS_ACT)

    # ================= PASS 1: S1, ZX, Zy =================
    asm.movz(24, 0)  # g = 0..G-1
    asm.label("_rs_p1_g")
    asm.ldr(9, 19, CTX_G)
    asm.cmp(24, 9)
    asm.b_cond("hs", "_rs_p1_done")

    asm.mov(0, 24)
    asm.bl("_assemble_firm")  # x0=nr, x1=nd, x2=nl
    asm.cbz(0, "_rs_p1_gn")
    asm.mov(25, 0)  # nr
    asm.str(1, SP, 104)  # nd
    asm.str(2, SP, 112)  # nl

    asm.ldr(9, 19, CTX_NFIRMS_ACT)
    asm.add_imm(9, 9, 1)
    asm.str(9, 19, CTX_NFIRMS_ACT)
    asm.ldr(9, 19, CTX_NDIFF_TOT)
    asm.add(9, 9, 1)
    asm.str(9, 19, CTX_NDIFF_TOT)
    asm.ldr(9, 19, CTX_NLEV_TOT)
    asm.add(9, 9, 2)
    asm.str(9, 19, CTX_NLEV_TOT)

    # Build HZ_i using hoisted 32B (2xQ) NEON loops: 2*za - zp (if prev) - zn (if next)
    asm.ldr(26, 19, CTX_ZI)
    asm.ldr(27, 19, CTX_HZI)
    asm.ldr(28, 19, CTX_DIFF_TS)
    asm.lsl_imm(16, 23, 3)  # row_bytes = L_pad * 8 (positive multiple of 32)
    asm.movz(9, 0)  # a
    asm.ldr(10, SP, 104)  # nd
    asm.mov(12, 26)  # za = &Z_i[0, 0]
    asm.mov(13, 27)  # hza = &HZ_i[0, 0]
    asm.label("_rs_hz_a")
    asm.cmp(9, 10)
    asm.b_cond("hs", "_rs_hz_lev")

    # Check has_prev (x14 = 1/0) and has_next (x15 = 1/0)
    asm.movz(14, 0)
    asm.cbz(9, "_rs_hz_chk_nx")
    asm.ldr_w_reg_lsl2(0, 28, 9)
    asm.sub_imm(1, 9, 1)
    asm.ldr_w_reg_lsl2(1, 28, 1)
    asm.sub(0, 0, 1)
    asm.cmp_imm(0, 1)
    asm.b_cond("ne", "_rs_hz_chk_nx")
    asm.movz(14, 1)

    asm.label("_rs_hz_chk_nx")
    asm.movz(15, 0)
    asm.add_imm(1, 9, 1)
    asm.cmp(1, 10)
    asm.b_cond("hs", "_rs_hz_vec")
    asm.ldr_w_reg_lsl2(0, 28, 1)
    asm.ldr_w_reg_lsl2(1, 28, 9)
    asm.sub(0, 0, 1)
    asm.cmp_imm(0, 1)
    asm.b_cond("ne", "_rs_hz_vec")
    asm.movz(15, 1)

    asm.label("_rs_hz_vec")
    asm.mov(0, 12)  # za_cur
    asm.mov(1, 13)  # hza_cur
    asm.mov(7, 16)  # remaining bytes (multiple of 32)
    asm.cbz(14, "_rs_hz_noprev")
    asm.sub(2, 12, 16)  # zp_cur
    asm.cbz(15, "_rs_hz_10")
    asm.add(5, 12, 16)  # zn_cur
    # Case 11: 2*za - zp - zn (32B/iter, bottom-tested)
    asm.label("_rs_hz_11")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.ldp_q_post(2, 3, 2, 32)
    asm.ldp_q_post(4, 5, 5, 32)
    asm.fadd_2d(0, 0, 0)
    asm.fadd_2d(1, 1, 1)
    asm.fsub_2d(0, 0, 2)
    asm.fsub_2d(1, 1, 3)
    asm.fsub_2d(0, 0, 4)
    asm.fsub_2d(1, 1, 5)
    asm.stp_q_post(0, 1, 1, 32)
    asm.subs_imm(7, 7, 32)
    asm.b_cond("ne", "_rs_hz_11")
    asm.b("_rs_hz_an")

    # Case 10: 2*za - zp
    asm.label("_rs_hz_10")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.ldp_q_post(2, 3, 2, 32)
    asm.fadd_2d(0, 0, 0)
    asm.fadd_2d(1, 1, 1)
    asm.fsub_2d(0, 0, 2)
    asm.fsub_2d(1, 1, 3)
    asm.stp_q_post(0, 1, 1, 32)
    asm.subs_imm(7, 7, 32)
    asm.b_cond("ne", "_rs_hz_10")
    asm.b("_rs_hz_an")

    asm.label("_rs_hz_noprev")
    asm.cbz(15, "_rs_hz_00")
    asm.add(5, 12, 16)  # zn_cur
    # Case 01: 2*za - zn
    asm.label("_rs_hz_01")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.ldp_q_post(4, 5, 5, 32)
    asm.fadd_2d(0, 0, 0)
    asm.fadd_2d(1, 1, 1)
    asm.fsub_2d(0, 0, 4)
    asm.fsub_2d(1, 1, 5)
    asm.stp_q_post(0, 1, 1, 32)
    asm.subs_imm(7, 7, 32)
    asm.b_cond("ne", "_rs_hz_01")
    asm.b("_rs_hz_an")

    # Case 00: 2*za
    asm.label("_rs_hz_00")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.fadd_2d(0, 0, 0)
    asm.fadd_2d(1, 1, 1)
    asm.stp_q_post(0, 1, 1, 32)
    asm.subs_imm(7, 7, 32)
    asm.b_cond("ne", "_rs_hz_00")

    asm.label("_rs_hz_an")
    asm.add(12, 12, 16)
    asm.add(13, 13, 16)
    asm.add_imm(9, 9, 1)
    asm.b("_rs_hz_a")

    # Copy level rows Z_i[nd..nr-1] -> HZ_i[nd..nr-1] (64B bottom-tested NEON copy + 32B tail)
    asm.label("_rs_hz_lev")
    asm.ldr(11, SP, 112)  # nl
    asm.cbz(11, "_rs_p1_accum")
    asm.mul(12, 10, 23)
    asm.lsl_imm(12, 12, 3)
    asm.add(0, 26, 12)  # src
    asm.add(1, 27, 12)  # dst
    asm.mul(2, 11, 23)
    asm.lsl_imm(2, 2, 3)  # bytes (positive multiple of 32!)
    asm.subs_imm(2, 2, 64)
    asm.b_cond("lo", "_rs_hz_cp32")
    asm.label("_rs_hz_cp64")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.ldp_q_post(2, 3, 0, 32)
    asm.stp_q_post(0, 1, 1, 32)
    asm.stp_q_post(2, 3, 1, 32)
    asm.subs_imm(2, 2, 64)
    asm.b_cond("hs", "_rs_hz_cp64")
    asm.label("_rs_hz_cp32")
    asm.adds_imm(2, 2, 64)
    asm.b_cond("eq", "_rs_p1_accum")
    asm.ldp_q(0, 1, 0, 0)
    asm.stp_q(0, 1, 1, 0)

    # Accumulate Zy += Z_i' y_i, ZX += Z_i' X_i, S1 += Z_i' HZ_i (hoisted ptrs + inlined NEON axpy)
    asm.label("_rs_p1_accum")
    asm.ldr(3, 19, CTX_ZY)
    asm.ldr(4, 19, CTX_ZX)
    asm.ldr(5, 19, CTX_S1)
    asm.ldr(6, 19, CTX_YI)
    asm.lsl_imm(7, 23, 3)  # x7 = L_pad * 8
    asm.lsl_imm(8, 22, 3)  # x8 = K_pad * 8
    asm.mov(13, 26)  # zr = Z_i
    asm.mov(14, 27)  # hzr = HZ_i
    asm.ldr(15, 19, CTX_XI)  # xr = X_i
    asm.movz(28, 0)  # r = 0..nr-1 (nr > 0 guaranteed)
    asm.label("_rs_p1_r")

    # Zy += y_i[r] * zr (inlined)
    asm.ldr_d_reg_lsl3(5, 6, 28)
    asm.mov(0, 3)
    asm.mov(1, 13)
    asm.mov(2, 23)
    emit_inline_axpy_pad4(asm, 5, "p1_zy")

    # Loop p = 0..L-1 (L > 0): fast integer zero-skip on zr[p], inlined ZX & S1 axpy
    asm.movz(16, 0)  # p
    asm.label("_rs_p1_p")
    asm.ldr_reg_lsl3(9, 13, 16)
    asm.cbz(9, "_rs_p1_pn")
    asm.fmov_d_x(5, 9)  # d5 = zp

    asm.madd(0, 16, 8, 4)  # &ZX[p, 0]
    asm.mov(1, 15)
    asm.mov(2, 22)
    emit_inline_axpy_pad4(asm, 5, "p1_zx")

    asm.madd(0, 16, 7, 5)  # &S1[p, 0]
    asm.mov(1, 14)
    asm.mov(2, 23)
    emit_inline_axpy_pad4(asm, 5, "p1_s1")

    asm.label("_rs_p1_pn")
    asm.add_imm(16, 16, 1)
    asm.cmp(16, 21)
    asm.b_cond("lo", "_rs_p1_p")

    asm.add(13, 13, 7)
    asm.add(14, 14, 7)
    asm.add(15, 15, 8)
    asm.add_imm(28, 28, 1)
    asm.cmp(28, 25)
    asm.b_cond("lo", "_rs_p1_r")

    asm.label("_rs_p1_gn")
    asm.add_imm(24, 24, 1)
    asm.b("_rs_p1_g")

    # Check active rows & firms
    asm.label("_rs_p1_done")
    asm.ldr(9, 19, CTX_NDIFF_TOT)
    asm.cbz(9, "_rs_err4")
    asm.ldr(9, 19, CTX_NFIRMS_ACT)
    asm.cmp_imm(9, 2)
    asm.b_cond("lo", "_rs_err4")

    # ================= 1-STEP GMM =================
    # W1 = pinv(S1)
    asm.ldr(0, 19, CTX_S1)
    asm.ldr(1, 19, CTX_W1)
    asm.mov(2, 21)
    asm.mov(3, 23)
    asm.bl("_sym_pinv")
    asm.cmp_imm(0, 0)
    asm.b_cond("lt", "_rs_err5")
    asm.str(0, 19, CTX_S1_RANK)
    asm.cmp(0, 20)
    asm.b_cond("lo", "_rs_err4")

    # Helper pattern emitted inline for 1-step (W1 -> B1_inv -> A1_proj -> b1)
    # and reused identically for 2-step (W2 -> V2 -> A2_proj -> b2)!
    def emit_gmm_solve_step(tag: str, w_ctx: int, inv_ctx: int, aproj_ctx: int, bpad_ctx: int, b_so_off: int):
        # WZX = W @ ZX [L x K_pad]
        asm.ldr(24, 19, w_ctx)
        asm.ldr(25, 19, CTX_ZX)
        asm.ldr(26, 19, CTX_WZX)
        asm.mov(0, 26)
        asm.mul(1, 21, 22)
        asm.lsl_imm(1, 1, 3)
        asm.bl("_neon_zero")
        asm.movz(27, 0)  # p
        asm.label(f"_gs_{tag}_wzx_p")
        asm.cmp(27, 21)
        asm.b_cond("hs", f"_gs_{tag}_bmat")
        asm.mul(13, 27, 23)
        asm.add(13, 24, 13, shift_lsl=3)  # W[p]
        asm.mul(14, 27, 22)
        asm.add(14, 26, 14, shift_lsl=3)  # WZX[p]
        asm.movz(28, 0)  # q
        asm.label(f"_gs_{tag}_wzx_q")
        asm.cmp(28, 21)
        asm.b_cond("hs", f"_gs_{tag}_wzx_pn")
        asm.ldr_d_reg_lsl3(0, 13, 28)
        asm.mov(0, 14)
        asm.mul(1, 28, 22)
        asm.add(1, 25, 1, shift_lsl=3)
        asm.mov(2, 22)
        asm.bl("_neon_axpy")
        asm.add_imm(28, 28, 1)
        asm.b(f"_gs_{tag}_wzx_q")
        asm.label(f"_gs_{tag}_wzx_pn")
        asm.add_imm(27, 27, 1)
        asm.b(f"_gs_{tag}_wzx_p")

        # B_mat = ZX' @ WZX [K x K_pad]
        asm.label(f"_gs_{tag}_bmat")
        asm.ldr(24, 19, CTX_BMAT)
        asm.mov(0, 24)
        asm.mul(1, 20, 22)
        asm.lsl_imm(1, 1, 3)
        asm.bl("_neon_zero")
        asm.movz(27, 0)  # q = 0..L-1
        asm.label(f"_gs_{tag}_bm_q")
        asm.cmp(27, 21)
        asm.b_cond("hs", f"_gs_{tag}_binv")
        asm.mul(13, 27, 22)
        asm.add(14, 25, 13, shift_lsl=3)  # zxq
        asm.add(15, 26, 13, shift_lsl=3)  # wzxq
        asm.movz(28, 0)  # i = 0..K-1
        asm.label(f"_gs_{tag}_bm_i")
        asm.cmp(28, 20)
        asm.b_cond("hs", f"_gs_{tag}_bm_qn")
        asm.ldr_d_reg_lsl3(0, 14, 28)
        asm.mul(0, 28, 22)
        asm.add(0, 24, 0, shift_lsl=3)
        asm.mov(1, 15)
        asm.mov(2, 22)
        asm.bl("_neon_axpy")
        asm.add_imm(28, 28, 1)
        asm.b(f"_gs_{tag}_bm_i")
        asm.label(f"_gs_{tag}_bm_qn")
        asm.add_imm(27, 27, 1)
        asm.b(f"_gs_{tag}_bm_q")

        # inv = pinv(B_mat), require rank == K
        asm.label(f"_gs_{tag}_binv")
        asm.ldr(0, 19, CTX_BMAT)
        asm.ldr(1, 19, inv_ctx)
        asm.mov(2, 20)
        asm.mov(3, 22)
        asm.bl("_sym_pinv")
        asm.cmp_imm(0, 0)
        asm.b_cond("lt", "_rs_err5")
        asm.cmp(0, 20)
        asm.b_cond("lo", "_rs_err4")

        # A_proj = inv @ WZX' [K x L_pad]
        asm.ldr(24, 19, inv_ctx)
        asm.ldr(25, 19, aproj_ctx)
        asm.mov(0, 25)
        asm.mul(1, 20, 23)
        asm.lsl_imm(1, 1, 3)
        asm.bl("_neon_zero")
        asm.movz(27, 0)  # i
        asm.label(f"_gs_{tag}_ap_i")
        asm.cmp(27, 20)
        asm.b_cond("hs", f"_gs_{tag}_beta")
        asm.mul(13, 27, 22)
        asm.add(13, 24, 13, shift_lsl=3)  # inv[i]
        asm.mul(14, 27, 23)
        asm.add(14, 25, 14, shift_lsl=3)  # A_proj[i]
        asm.movz(28, 0)  # p
        asm.label(f"_gs_{tag}_ap_p")
        asm.cmp(28, 21)
        asm.b_cond("hs", f"_gs_{tag}_ap_in")
        asm.mov(0, 13)
        asm.mul(1, 28, 22)
        asm.add(1, 26, 1, shift_lsl=3)  # WZX[p]
        asm.mov(2, 22)
        asm.bl("_neon_dot")
        asm.str_d_reg_lsl3(0, 14, 28)
        asm.add_imm(28, 28, 1)
        asm.b(f"_gs_{tag}_ap_p")
        asm.label(f"_gs_{tag}_ap_in")
        asm.add_imm(27, 27, 1)
        asm.b(f"_gs_{tag}_ap_i")

        # beta = A_proj @ Zy -> b_pad & SpecOut[b_so_off]
        asm.label(f"_gs_{tag}_beta")
        asm.ldr(24, 19, bpad_ctx)
        asm.mov(0, 24)
        asm.lsl_imm(1, 22, 3)
        asm.bl("_neon_zero")
        asm.ldr(26, 19, CTX_ZY)
        asm.ldr(28, SP, 64)
        asm.add_imm(28, 28, b_so_off)
        asm.movz(27, 0)
        asm.label(f"_gs_{tag}_b_i")
        asm.cmp(27, 20)
        asm.b_cond("hs", f"_gs_{tag}_done")
        asm.mul(0, 27, 23)
        asm.add(0, 25, 0, shift_lsl=3)
        asm.mov(1, 26)
        asm.mov(2, 23)
        asm.bl("_neon_dot")
        # Check finite
        asm.fmov_x_d(9, 0)
        asm.ubfx(9, 9, 52, 11)
        asm.cmp_imm(9, 0x7FF)
        asm.b_cond("eq", "_rs_err5")
        asm.str_d_reg_lsl3(0, 24, 27)
        asm.str_d_reg_lsl3(0, 28, 27)
        asm.add_imm(27, 27, 1)
        asm.b(f"_gs_{tag}_b_i")
        asm.label(f"_gs_{tag}_done")

    emit_gmm_solve_step("s1", CTX_W1, CTX_BINV, CTX_A1P, CTX_B1PAD, SO_B1)

    # ================= PASS 2: U = [Z_i' e1_i] + 1-Step AR(1)/AR(2) =================
    asm.movi_2d_zero(0)
    asm.stp_d(0, 0, SP, 72)  # ar1_num, ar1_d1
    asm.stp_d(0, 0, SP, 88)  # ar2_num, ar2_d1
    asm.movz(9, 0)
    asm.str(9, SP, 120)  # f_act = 0

    for ctx_v, sz_r in [(CTX_WX1, 22), (CTX_WX2, 22), (CTX_ZEWE1, 23), (CTX_ZEWE2, 23)]:
        asm.ldr(0, 19, ctx_v)
        asm.lsl_imm(1, sz_r, 3)
        asm.bl("_neon_zero")

    asm.movz(24, 0)  # g
    asm.label("_rs_p2_g")
    asm.ldr(9, 19, CTX_G)
    asm.cmp(24, 9)
    asm.b_cond("hs", "_rs_p2_done")
    asm.mov(0, 24)
    asm.bl("_assemble_firm")
    asm.cbz(0, "_rs_p2_gn")
    asm.mov(25, 0)  # nr
    asm.str(1, SP, 104)  # nd

    asm.ldr(9, SP, 120)  # f_act
    asm.mul(10, 9, 23)
    asm.ldr(26, 19, CTX_U)
    asm.add(26, 26, 10, shift_lsl=3)  # ug = &U[f_act, 0]
    asm.mov(0, 26)
    asm.lsl_imm(1, 23, 3)
    asm.bl("_neon_zero")

    # r = 0..nr-1 (nr > 0): e1_i[r] = y_i[r] - X_i[r] . b1; ug += e1_i[r] * Z_i[r] (inlined)
    asm.ldr(3, 19, CTX_B1PAD)
    asm.ldr(4, 19, CTX_YI)
    asm.ldr(5, 19, CTX_EI)
    asm.lsl_imm(7, 23, 3)  # L_pad * 8
    asm.lsl_imm(8, 22, 3)  # K_pad * 8
    asm.ldr(13, 19, CTX_XI)
    asm.ldr(14, 19, CTX_ZI)
    asm.movz(28, 0)
    asm.label("_rs_p2_r")
    asm.mov(0, 13)
    asm.mov(1, 3)
    asm.mov(2, 22)
    emit_inline_dot_pad4(asm, "p2_xb")
    asm.ldr_d_reg_lsl3(1, 4, 28)
    asm.fsub_d(5, 1, 0)  # d5 = er
    asm.str_d_reg_lsl3(5, 5, 28)
    asm.mov(0, 26)
    asm.mov(1, 14)
    asm.mov(2, 23)
    emit_inline_axpy_pad4(asm, 5, "p2_ug")
    asm.add(13, 13, 8)
    asm.add(14, 14, 7)
    asm.add_imm(28, 28, 1)
    asm.cmp(28, 25)
    asm.b_cond("lo", "_rs_p2_r")

    # Accumulate AR(1) and AR(2) statistics for firm g (reusable helper for 1-step & 2-step)
    def emit_ar_firm_accum(tag: str, u_reg: int):
        asm.label(f"_ar_{tag}_start")
        asm.movi_2d_zero(8)  # we1
        asm.movi_2d_zero(9)  # we2
        asm.ldr(27, SP, 104)  # nd
        asm.cbz(27, f"_ar_{tag}_fin")
        asm.ldr(13, 19, CTX_DIFF_TS)
        asm.ldr(14, 19, CTX_EI)
        asm.ldr(3, 19, CTX_WX1)
        asm.ldr(4, 19, CTX_WX2)
        asm.ldr(5, 19, CTX_XI)  # xr running ptr
        asm.lsl_imm(6, 22, 3)  # K_pad * 8
        asm.movz(28, 0)  # a
        asm.label(f"_ar_{tag}_a")
        asm.ldr_w_reg_lsl2(15, 13, 28)  # ta
        asm.ldr_d_reg_lsl3(12, 14, 28)  # ea
        asm.movi_2d_zero(10)  # w1 = 0
        asm.movi_2d_zero(11)  # w2 = 0

        # Check a >= 1 and diff_ts[a-1] == ta - 1
        asm.cbz(28, f"_ar_{tag}_chk2")
        asm.sub_imm(16, 28, 1)
        asm.ldr_w_reg_lsl2(9, 13, 16)
        asm.sub_imm(10, 15, 1)
        asm.cmp(9, 10)
        asm.b_cond("ne", f"_ar_{tag}_chk2")
        asm.ldr_d_reg_lsl3(10, 14, 16)  # w1 = e[a-1]

        asm.label(f"_ar_{tag}_chk2")
        asm.cmp_imm(28, 2)
        asm.b_cond("lo", f"_ar_{tag}_chk2b")
        asm.sub_imm(16, 28, 2)
        asm.ldr_w_reg_lsl2(9, 13, 16)
        asm.sub_imm(10, 15, 2)
        asm.cmp(9, 10)
        asm.b_cond("ne", f"_ar_{tag}_chk2b")
        asm.ldr_d_reg_lsl3(11, 14, 16)
        asm.b(f"_ar_{tag}_acc")

        asm.label(f"_ar_{tag}_chk2b")
        asm.cbz(28, f"_ar_{tag}_acc")
        asm.sub_imm(16, 28, 1)
        asm.ldr_w_reg_lsl2(9, 13, 16)
        asm.sub_imm(10, 15, 2)
        asm.cmp(9, 10)
        asm.b_cond("ne", f"_ar_{tag}_acc")
        asm.ldr_d_reg_lsl3(11, 14, 16)

        asm.label(f"_ar_{tag}_acc")
        asm.fmadd_d(8, 10, 12, 8)
        asm.fmadd_d(9, 11, 12, 9)
        asm.fcmp_d_zero(10)
        asm.b_cond("eq", f"_ar_{tag}_wx2")
        asm.mov(0, 3)
        asm.mov(1, 5)
        asm.mov(2, 22)
        emit_inline_axpy_pad4(asm, 10, f"ar_{tag}_wx1")

        asm.label(f"_ar_{tag}_wx2")
        asm.fcmp_d_zero(11)
        asm.b_cond("eq", f"_ar_{tag}_an")
        asm.mov(0, 4)
        asm.mov(1, 5)
        asm.mov(2, 22)
        emit_inline_axpy_pad4(asm, 11, f"ar_{tag}_wx2")

        asm.label(f"_ar_{tag}_an")
        asm.add(5, 5, 6)
        asm.add_imm(28, 28, 1)
        asm.cmp(28, 27)
        asm.b_cond("lo", f"_ar_{tag}_a")

        asm.label(f"_ar_{tag}_fin")
        asm.ldp_d(0, 1, SP, 72)
        asm.fadd_d(0, 0, 8)
        asm.fmadd_d(1, 8, 8, 1)
        asm.stp_d(0, 1, SP, 72)
        asm.ldp_d(0, 1, SP, 88)
        asm.fadd_d(0, 0, 9)
        asm.fmadd_d(1, 9, 9, 1)
        asm.stp_d(0, 1, SP, 88)

        asm.ldr(0, 19, CTX_ZEWE1)
        asm.mov(1, u_reg)
        asm.mov(2, 23)
        emit_inline_axpy_pad4(asm, 8, f"ar_{tag}_z1")

        asm.ldr(0, 19, CTX_ZEWE2)
        asm.mov(1, u_reg)
        asm.mov(2, 23)
        emit_inline_axpy_pad4(asm, 9, f"ar_{tag}_z2")

    asm.label("_rs_p2_ar")
    emit_ar_firm_accum("s1", 26)

    asm.ldr(9, SP, 120)
    asm.add_imm(9, 9, 1)
    asm.str(9, SP, 120)
    asm.label("_rs_p2_gn")
    asm.add_imm(24, 24, 1)
    asm.b("_rs_p2_g")

    # S2 = U' @ U using 2x4 Register-Blocked NEON SYRK!
    asm.label("_rs_p2_done")
    asm.ldr(0, 19, CTX_S2)
    asm.mul(1, 21, 23)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_neon_zero")

    asm.ldr(0, 19, CTX_S2)
    asm.ldr(1, 19, CTX_U)
    asm.ldr(2, SP, 120)  # f_act
    asm.mov(3, 21)
    asm.mov(4, 23)
    asm.bl("_neon_syrk_2x4")

    # V1 = A1_proj @ S2 @ A1_proj'
    asm.ldr(24, 19, CTX_A1P)
    asm.ldr(25, 19, CTX_S2)
    asm.ldr(26, 19, CTX_A1S2)
    asm.mov(0, 26)
    asm.mul(1, 20, 23)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_neon_zero")
    asm.movz(27, 0)  # i
    asm.label("_rs_a1s2_i")
    asm.cmp(27, 20)
    asm.b_cond("hs", "_rs_v1_comp")
    asm.mul(13, 27, 23)
    asm.add(14, 24, 13, shift_lsl=3)  # A1_proj[i]
    asm.add(15, 26, 13, shift_lsl=3)  # A1_S2[i]
    asm.movz(28, 0)  # p
    asm.label("_rs_a1s2_p")
    asm.cmp(28, 21)
    asm.b_cond("hs", "_rs_a1s2_in")
    asm.ldr_d_reg_lsl3(0, 14, 28)
    asm.mov(0, 15)
    asm.mul(1, 28, 23)
    asm.add(1, 25, 1, shift_lsl=3)
    asm.mov(2, 23)
    asm.bl("_neon_axpy")
    asm.add_imm(28, 28, 1)
    asm.b("_rs_a1s2_p")
    asm.label("_rs_a1s2_in")
    asm.add_imm(27, 27, 1)
    asm.b("_rs_a1s2_i")

    asm.label("_rs_v1_comp")
    asm.ldr(25, 19, CTX_V1)
    asm.mov(0, 25)
    asm.mul(1, 20, 22)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_neon_zero")
    asm.ldr(15, SP, 64)
    asm.add_imm(15, 15, SO_SE1)
    asm.movz(27, 0)  # i
    asm.label("_rs_v1_i")
    asm.cmp(27, 20)
    asm.b_cond("hs", "_rs_ar1_fin")
    asm.mul(13, 27, 23)
    asm.add(13, 26, 13, shift_lsl=3)  # A1_S2[i]
    asm.mul(14, 27, 22)
    asm.add(14, 25, 14, shift_lsl=3)  # V1[i]
    asm.movz(28, 0)  # j
    asm.label("_rs_v1_j")
    asm.cmp(28, 20)
    asm.b_cond("hs", "_rs_v1_diag")
    asm.mov(0, 13)
    asm.mul(1, 28, 23)
    asm.add(1, 24, 1, shift_lsl=3)
    asm.mov(2, 23)
    asm.bl("_neon_dot")
    asm.str_d_reg_lsl3(0, 14, 28)
    asm.add_imm(28, 28, 1)
    asm.b("_rs_v1_j")
    asm.label("_rs_v1_diag")
    asm.ldr_d_reg_lsl3(0, 14, 27)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_rs_v1_sqrt")
    asm.mov_imm64(9, 0x7FF8000000000000)
    asm.fmov_d_x(0, 9)
    asm.b("_rs_v1_st")
    asm.label("_rs_v1_sqrt")
    asm.fsqrt_d(0, 0)
    asm.label("_rs_v1_st")
    asm.str_d_reg_lsl3(0, 15, 27)
    asm.add_imm(27, 27, 1)
    asm.b("_rs_v1_i")

    # Helper to finalize AR(1) and AR(2) z-stats
    def emit_ar_finalize(tag: str, aproj_ctx: int, v_ctx: int, so_ar1: int, so_ar2: int):
        asm.label(f"_arfin_{tag}")
        asm.movi_2d_zero(8)  # d2_1
        asm.movi_2d_zero(9)  # d3_1
        asm.movi_2d_zero(10)  # d2_2
        asm.movi_2d_zero(11)  # d3_2
        asm.ldr(24, 19, aproj_ctx)
        asm.ldr(25, 19, v_ctx)
        asm.ldr(26, 19, CTX_WX1)
        asm.ldr(27, 19, CTX_WX2)
        asm.movz(28, 0)
        asm.label(f"_arfin_{tag}_i")
        asm.cmp(28, 20)
        asm.b_cond("hs", f"_arfin_{tag}_div")
        asm.ldr_d_reg_lsl3(12, 26, 28)  # wX1[i]
        asm.ldr_d_reg_lsl3(13, 27, 28)  # wX2[i]
        asm.mul(14, 28, 23)
        asm.add(14, 24, 14, shift_lsl=3)  # A_proj[i]
        asm.mov(0, 14)
        asm.ldr(1, 19, CTX_ZEWE1)
        asm.mov(2, 23)
        asm.bl("_neon_dot")
        asm.fmadd_d(8, 12, 0, 8)
        asm.mov(0, 14)
        asm.ldr(1, 19, CTX_ZEWE2)
        asm.mov(2, 23)
        asm.bl("_neon_dot")
        asm.fmadd_d(10, 13, 0, 10)

        asm.mul(14, 28, 22)
        asm.add(14, 25, 14, shift_lsl=3)  # V[i]
        asm.mov(0, 14)
        asm.mov(1, 26)
        asm.mov(2, 22)
        asm.bl("_neon_dot")
        asm.fmadd_d(9, 12, 0, 9)
        asm.mov(0, 14)
        asm.mov(1, 27)
        asm.mov(2, 22)
        asm.bl("_neon_dot")
        asm.fmadd_d(11, 13, 0, 11)

        asm.add_imm(28, 28, 1)
        asm.b(f"_arfin_{tag}_i")

        asm.label(f"_arfin_{tag}_div")
        asm.ldr(14, SP, 64)
        asm.ldr_d_lit(15, "_sp_2p0")
        asm.mov_imm64(15, 0x7FF8000000000000)  # quiet NaN

        # AR1
        asm.ldp_d(0, 1, SP, 72)  # num, d1
        asm.fmsub_d(1, 15, 8, 1)  # d1 - 2*d2_1
        asm.fadd_d(1, 1, 9)  # + d3_1
        asm.fcmp_d_zero(1)
        asm.b_cond("gt", f"_arfin_{tag}_ok1")
        asm.fmov_d_x(0, 15)
        asm.b(f"_arfin_{tag}_st1")
        asm.label(f"_arfin_{tag}_ok1")
        asm.fsqrt_d(1, 1)
        asm.fdiv_d(0, 0, 1)
        asm.label(f"_arfin_{tag}_st1")
        asm.str_d(0, 14, so_ar1)

        # AR2
        asm.ldp_d(0, 1, SP, 88)
        asm.fmsub_d(1, 15, 10, 1)
        asm.fadd_d(1, 1, 11)
        asm.fcmp_d_zero(1)
        asm.b_cond("gt", f"_arfin_{tag}_ok2")
        asm.fmov_d_x(0, 15)
        asm.b(f"_arfin_{tag}_st2")
        asm.label(f"_arfin_{tag}_ok2")
        asm.fsqrt_d(1, 1)
        asm.fdiv_d(0, 0, 1)
        asm.label(f"_arfin_{tag}_st2")
        asm.str_d(0, 14, so_ar2)

    asm.label("_rs_ar1_fin")
    emit_ar_finalize("s1", CTX_A1P, CTX_V1, SO_AR1_1, SO_AR2_1)

    # ================= 2-STEP OPTIMAL GMM =================
    asm.ldr(0, 19, CTX_S2)
    asm.ldr(1, 19, CTX_W2)
    asm.mov(2, 21)
    asm.mov(3, 23)
    asm.bl("_sym_pinv")
    asm.cmp_imm(0, 0)
    asm.b_cond("lt", "_rs_err5")
    asm.str(0, 19, CTX_S2_RANK)
    asm.cmp(0, 20)
    asm.b_cond("lo", "_rs_err4")

    emit_gmm_solve_step("s2", CTX_W2, CTX_V2, CTX_A2P, CTX_B2PAD, SO_B2)

    # Store SE2_UNC = sqrt(diag(V2))
    asm.ldr(24, 19, CTX_V2)
    asm.ldr(25, SP, 64)
    asm.add_imm(25, 25, SO_SE2_UNC)
    asm.movz(27, 0)
    asm.label("_rs_se2u_lp")
    asm.cmp(27, 20)
    asm.b_cond("hs", "_rs_hansen")
    asm.mul(9, 27, 22)
    asm.add(9, 24, 9, shift_lsl=3)
    asm.ldr_d_reg_lsl3(0, 9, 27)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_rs_se2u_sq")
    asm.mov_imm64(10, 0x7FF8000000000000)
    asm.fmov_d_x(0, 10)
    asm.b("_rs_se2u_st")
    asm.label("_rs_se2u_sq")
    asm.fsqrt_d(0, 0)
    asm.label("_rs_se2u_st")
    asm.str_d_reg_lsl3(0, 25, 27)
    asm.add_imm(27, 27, 1)
    asm.b("_rs_se2u_lp")

    # Ze2 = Zy - ZX @ b2; w_vec = W2 @ Ze2; HANSEN_J = Ze2 . w_vec
    asm.label("_rs_hansen")
    asm.ldr(24, 19, CTX_ZE2)
    asm.mov(0, 24)
    asm.lsl_imm(1, 23, 3)
    asm.bl("_neon_zero")
    asm.ldr(25, 19, CTX_ZX)
    asm.ldr(26, 19, CTX_ZY)
    asm.ldr(14, 19, CTX_B2PAD)
    asm.movz(27, 0)
    asm.label("_rs_ze2_p")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_rs_wvec")
    asm.mul(0, 27, 22)
    asm.add(0, 25, 0, shift_lsl=3)
    asm.mov(1, 14)
    asm.mov(2, 22)
    asm.bl("_neon_dot")
    asm.ldr_d_reg_lsl3(1, 26, 27)
    asm.fsub_d(0, 1, 0)
    asm.str_d_reg_lsl3(0, 24, 27)
    asm.add_imm(27, 27, 1)
    asm.b("_rs_ze2_p")

    asm.label("_rs_wvec")
    asm.ldr(25, 19, CTX_WVEC)
    asm.mov(0, 25)
    asm.lsl_imm(1, 23, 3)
    asm.bl("_neon_zero")
    asm.ldr(26, 19, CTX_W2)
    asm.movz(27, 0)
    asm.label("_rs_wv_p")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_rs_hj_dot")
    asm.mul(0, 27, 23)
    asm.add(0, 26, 0, shift_lsl=3)
    asm.mov(1, 24)
    asm.mov(2, 23)
    asm.bl("_neon_dot")
    asm.str_d_reg_lsl3(0, 25, 27)
    asm.add_imm(27, 27, 1)
    asm.b("_rs_wv_p")

    asm.label("_rs_hj_dot")
    asm.mov(0, 24)
    asm.mov(1, 25)
    asm.mov(2, 23)
    asm.bl("_neon_dot")
    asm.ldr(9, SP, 64)
    asm.str_d(0, 9, SO_HANSEN_J)

    # ================= PASS 3: WINDMEIJER (2005) D_inner + 2-STEP AR(1)/AR(2) =================
    asm.ldr(0, 19, CTX_DINNER)
    asm.mul(1, 21, 22)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_neon_zero")

    asm.movi_2d_zero(0)
    asm.stp_d(0, 0, SP, 72)
    asm.stp_d(0, 0, SP, 88)
    asm.movz(9, 0)
    asm.str(9, SP, 120)

    for ctx_v, sz_r in [(CTX_WX1, 22), (CTX_WX2, 22), (CTX_ZEWE1, 23), (CTX_ZEWE2, 23)]:
        asm.ldr(0, 19, ctx_v)
        asm.lsl_imm(1, sz_r, 3)
        asm.bl("_neon_zero")

    asm.movz(24, 0)  # g
    asm.label("_rs_p3_g")
    asm.ldr(9, 19, CTX_G)
    asm.cmp(24, 9)
    asm.b_cond("hs", "_rs_p3_done")
    asm.mov(0, 24)
    asm.bl("_assemble_firm")
    asm.cbz(0, "_rs_p3_gn")
    asm.mov(25, 0)  # nr
    asm.str(1, SP, 104)  # nd

    # ug = &U[f_act, 0], s_i = ug . w_vec (in d14)
    asm.ldr(9, SP, 120)
    asm.mul(10, 9, 23)
    asm.ldr(26, 19, CTX_U)
    asm.add(26, 26, 10, shift_lsl=3)  # x26 = ug
    asm.mov(0, 26)
    asm.ldr(1, 19, CTX_WVEC)
    asm.mov(2, 23)
    asm.bl("_neon_dot")
    asm.fmov_d(14, 0)  # d14 = s_i

    asm.ldr(0, 19, CTX_VTMP)
    asm.lsl_imm(1, 22, 3)
    asm.bl("_neon_zero")
    asm.ldr(0, 19, CTX_UTMP)
    asm.lsl_imm(1, 23, 3)
    asm.bl("_neon_zero")

    # Hoist Pass 3 row-loop pointers & inline NEON dot/axpy (nr > 0 guaranteed)
    asm.ldr(3, 19, CTX_WVEC)
    asm.ldr(4, 19, CTX_VTMP)
    asm.ldr(5, 19, CTX_B2PAD)
    asm.ldr(6, 19, CTX_UTMP)
    asm.lsl_imm(7, 23, 3)  # L_pad * 8
    asm.lsl_imm(8, 22, 3)  # K_pad * 8
    asm.ldr(10, 19, CTX_YI)
    asm.ldr(11, 19, CTX_EI)
    asm.ldr(12, 19, CTX_DINNER)
    asm.ldr(13, 19, CTX_ZI)  # zr running ptr
    asm.ldr(14, 19, CTX_XI)  # xr running ptr
    asm.movz(28, 0)  # r = 0..nr-1
    asm.label("_rs_p3_r")

    # zw = zr . w_vec; v_tmp += zw * xr
    asm.mov(0, 13)
    asm.mov(1, 3)
    asm.mov(2, 23)
    emit_inline_dot_pad4(asm, "p3_zw")
    asm.fmov_d(5, 0)
    asm.mov(0, 4)
    asm.mov(1, 14)
    asm.mov(2, 22)
    emit_inline_axpy_pad4(asm, 5, "p3_vt")

    # e2r = y_i[r] - xr . b2_pad; e_i[r] = e2r; u_tmp += e2r * zr
    asm.mov(0, 14)
    asm.mov(1, 5)
    asm.mov(2, 22)
    emit_inline_dot_pad4(asm, "p3_xb")
    asm.ldr_d_reg_lsl3(1, 10, 28)
    asm.fsub_d(5, 1, 0)
    asm.str_d_reg_lsl3(5, 11, 28)
    asm.mov(0, 6)
    asm.mov(1, 13)
    asm.mov(2, 23)
    emit_inline_axpy_pad4(asm, 5, "p3_ut")

    # For p = 0..L-1 (L > 0): fast integer zero-skip on zr[p], inlined D_inner axpy
    asm.movz(15, 0)
    asm.label("_rs_p3_p")
    asm.ldr_reg_lsl3(9, 13, 15)
    asm.cbz(9, "_rs_p3_pn")
    asm.fmov_d_x(5, 9)
    asm.fmul_d(5, 5, 14)  # d5 = s_i * zr[p]
    asm.madd(0, 15, 8, 12)  # &D_inner[p, 0]
    asm.mov(1, 14)
    asm.mov(2, 22)
    emit_inline_axpy_pad4(asm, 5, "p3_di")
    asm.label("_rs_p3_pn")
    asm.add_imm(15, 15, 1)
    asm.cmp(15, 21)
    asm.b_cond("lo", "_rs_p3_p")

    asm.add(13, 13, 7)
    asm.add(14, 14, 8)
    asm.add_imm(28, 28, 1)
    asm.cmp(28, 25)
    asm.b_cond("lo", "_rs_p3_r")

    # D_inner += u_i @ v_tmp' (inlined, running D_inner row ptr + exact +0.0 skip)
    asm.label("_rs_p3_uv")
    # x4 = v_tmp, x12 = D_inner, x8 = K_pad * 8 are still live!
    asm.movz(28, 0)
    asm.label("_rs_p3_uvp")
    asm.ldr_reg_lsl3(9, 26, 28)
    asm.cbz(9, "_rs_p3_uvn")
    asm.fmov_d_x(5, 9)
    asm.mov(0, 12)
    asm.mov(1, 4)
    asm.mov(2, 22)
    emit_inline_axpy_pad4(asm, 5, "p3_uv")
    asm.label("_rs_p3_uvn")
    asm.add(12, 12, 8)
    asm.add_imm(28, 28, 1)
    asm.cmp(28, 21)
    asm.b_cond("lo", "_rs_p3_uvp")

    asm.label("_rs_p3_ar")
    asm.ldr(26, 19, CTX_UTMP)
    emit_ar_firm_accum("s2", 26)

    asm.ldr(9, SP, 120)
    asm.add_imm(9, 9, 1)
    asm.str(9, SP, 120)
    asm.label("_rs_p3_gn")
    asm.add_imm(24, 24, 1)
    asm.b("_rs_p3_g")

    # D = A2_proj @ D_inner [K x K_pad]
    asm.label("_rs_p3_done")
    asm.ldr(24, 19, CTX_A2P)
    asm.ldr(25, 19, CTX_DINNER)
    asm.ldr(26, 19, CTX_DMAT)
    asm.mov(0, 26)
    asm.mul(1, 20, 22)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_neon_zero")
    asm.movz(27, 0)
    asm.label("_rs_d_i")
    asm.cmp(27, 20)
    asm.b_cond("hs", "_rs_tmpkk")
    asm.mul(13, 27, 23)
    asm.add(13, 24, 13, shift_lsl=3)  # A2_proj[i]
    asm.mul(14, 27, 22)
    asm.add(14, 26, 14, shift_lsl=3)  # D[i]
    asm.movz(28, 0)
    asm.label("_rs_d_p")
    asm.cmp(28, 21)
    asm.b_cond("hs", "_rs_d_in")
    asm.ldr_d_reg_lsl3(0, 13, 28)
    asm.mov(0, 14)
    asm.mul(1, 28, 22)
    asm.add(1, 25, 1, shift_lsl=3)
    asm.mov(2, 22)
    asm.bl("_neon_axpy")
    asm.add_imm(28, 28, 1)
    asm.b("_rs_d_p")
    asm.label("_rs_d_in")
    asm.add_imm(27, 27, 1)
    asm.b("_rs_d_i")

    # tmpKK = D @ V1 [K x K_pad]
    asm.label("_rs_tmpkk")
    asm.ldr(24, 19, CTX_V1)
    asm.ldr(25, 19, CTX_TMPKK)
    asm.mov(0, 25)
    asm.mul(1, 20, 22)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_neon_zero")
    asm.movz(27, 0)
    asm.label("_rs_tk_i")
    asm.cmp(27, 20)
    asm.b_cond("hs", "_rs_vw")
    asm.mul(13, 27, 22)
    asm.add(14, 26, 13, shift_lsl=3)  # D[i]
    asm.add(15, 25, 13, shift_lsl=3)  # tmpKK[i]
    asm.movz(28, 0)
    asm.label("_rs_tk_m")
    asm.cmp(28, 20)
    asm.b_cond("hs", "_rs_tk_in")
    asm.ldr_d_reg_lsl3(0, 14, 28)
    asm.mov(0, 15)
    asm.mul(1, 28, 22)
    asm.add(1, 24, 1, shift_lsl=3)
    asm.mov(2, 22)
    asm.bl("_neon_axpy")
    asm.add_imm(28, 28, 1)
    asm.b("_rs_tk_m")
    asm.label("_rs_tk_in")
    asm.add_imm(27, 27, 1)
    asm.b("_rs_tk_i")

    # V_W[i, j] = V2[i, j] + D[i].V2[j] + V2[i].D[j] + tmpKK[i].D[j]
    asm.label("_rs_vw")
    asm.ldr(24, 19, CTX_V2)
    asm.ldr(27, 19, CTX_VW)
    asm.mov(0, 27)
    asm.mul(1, 20, 22)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_neon_zero")
    # Save x27 (VW) on stack? No, use x15 for VW_row, x27 for i, x28 for j!
    asm.movz(27, 0)  # i
    asm.label("_rs_vw_i")
    asm.cmp(27, 20)
    asm.b_cond("hs", "_rs_ar2_fin")
    asm.mul(13, 27, 22)
    asm.lsl_imm(13, 13, 3)  # i * K_pad * 8
    asm.add(14, 26, 13)  # D[i]
    asm.add(15, 24, 13)  # V2[i]
    asm.add(16, 25, 13)  # tmpKK[i]
    asm.ldr(17, 19, CTX_VW)
    asm.add(17, 17, 13)  # VW[i]
    asm.movz(28, 0)  # j
    asm.label("_rs_vw_j")
    asm.cmp(28, 20)
    asm.b_cond("hs", "_rs_vw_diag")
    asm.mul(9, 28, 22)
    asm.lsl_imm(9, 9, 3)
    asm.add(10, 26, 9)  # D[j]
    asm.add(11, 24, 9)  # V2[j]

    # acc = V2[i, j] + D[i].V2[j] + V2[i].D[j] + tmpKK[i].D[j]
    asm.ldr_d_reg_lsl3(8, 15, 28)
    asm.mov(0, 14)
    asm.mov(1, 11)
    asm.mov(2, 22)
    asm.bl("_neon_dot")
    asm.fadd_d(8, 8, 0)
    asm.mov(0, 15)
    asm.mov(1, 10)
    asm.mov(2, 22)
    asm.bl("_neon_dot")
    asm.fadd_d(8, 8, 0)
    asm.mov(0, 16)
    asm.mov(1, 10)
    asm.mov(2, 22)
    asm.bl("_neon_dot")
    asm.fadd_d(8, 8, 0)
    asm.str_d_reg_lsl3(8, 17, 28)
    asm.add_imm(28, 28, 1)
    asm.b("_rs_vw_j")

    asm.label("_rs_vw_diag")
    asm.ldr_d_reg_lsl3(0, 17, 27)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_rs_vw_sq")
    asm.mov_imm64(9, 0x7FF8000000000000)
    asm.fmov_d_x(0, 9)
    asm.b("_rs_vw_st")
    asm.label("_rs_vw_sq")
    asm.fsqrt_d(0, 0)
    asm.label("_rs_vw_st")
    asm.ldr(9, SP, 64)
    asm.add_imm(9, 9, SO_SE2_WC)
    asm.str_d_reg_lsl3(0, 9, 27)
    asm.add_imm(27, 27, 1)
    asm.b("_rs_vw_i")

    asm.label("_rs_ar2_fin")
    emit_ar_finalize("s2", CTX_A2P, CTX_VW, SO_AR1_2, SO_AR2_2)

    # Store metadata into SpecOut
    asm.ldr(14, SP, 64)
    asm.ldr(9, 19, CTX_SPEC_IDX)
    asm.str(9, 14, SO_SPEC_IDX)
    asm.ldr(9, 19, CTX_NDIFF_TOT)
    asm.str(9, 14, SO_N_DIFF)
    asm.ldr(9, 19, CTX_NLEV_TOT)
    asm.str(9, 14, SO_N_LEV)
    asm.ldr(9, 19, CTX_NFIRMS_ACT)
    asm.str(9, 14, SO_N_FIRMS)
    asm.str(20, 14, SO_K)
    asm.str(21, 14, SO_L)
    asm.ldr(9, 19, CTX_S1_RANK)
    asm.str(9, 14, SO_S1_RANK)
    asm.ldr(10, 19, CTX_S2_RANK)
    asm.str(10, 14, SO_S2_RANK)
    asm.subs(11, 10, 20)
    asm.movz(12, 0)
    asm.csel(11, 11, 12, "hi")
    asm.str(11, 14, SO_DF)

    asm.movz(0, 0)
    asm.b("_rs_epilogue")

    asm.label("_rs_err2")
    asm.movz(0, 2)
    asm.b("_rs_epilogue")
    asm.label("_rs_err4")
    asm.movz(0, 4)
    asm.b("_rs_epilogue")
    asm.label("_rs_err5")
    asm.movz(0, 5)

    asm.label("_rs_epilogue")
    asm.ldp_d(8, 9, SP, 0)
    asm.ldp_d(10, 11, SP, 16)
    asm.ldp_d(12, 13, SP, 32)
    asm.ldp_d(14, 15, SP, 48)
    asm.add_imm(SP, SP, 128)
    asm.ldp_post(28, 19, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_spec_subroutine(asm: Arm64Asm) -> None:
    """Emit _print_spec(x0=SpecOut*): prints all fields in exact 17-digit format."""
    labels = [
        ("_k_spec", b"SPEC=\x00"),
        ("_k_ndiff", b"N_DIFF=\x00"),
        ("_k_nlev", b"N_LEV=\x00"),
        ("_k_nfirms", b"N_FIRMS=\x00"),
        ("_k_k", b"K=\x00"),
        ("_k_l", b"L=\x00"),
        ("_k_s1r", b"S1_RANK=\x00"),
        ("_k_s2r", b"S2_RANK=\x00"),
        ("_k_df", b"DF=\x00"),
        ("_k_b1", b"B1_\x00"),
        ("_k_se1", b"SE1_\x00"),
        ("_k_b2", b"B2_\x00"),
        ("_k_se2u", b"SE2_UNC_\x00"),
        ("_k_se2w", b"SE2_WC_\x00"),
        ("_k_hj", b"HANSEN_J=\x00"),
        ("_k_ar11", b"AR1_1=\x00"),
        ("_k_ar21", b"AR2_1=\x00"),
        ("_k_ar12", b"AR1_2=\x00"),
        ("_k_ar22", b"AR2_2=\x00"),
        ("_k_eq", b"=\x00"),
        ("_k_nl", b"\n\x00"),
    ]
    for lbl, raw in labels:
        asm.add_rodata(lbl, raw, align=4)

    # Fixed 16-byte slots for the 8 spec names
    spec_names = [
        b"diff_all",
        b"diff_lag4",
        b"diff_lag3",
        b"diff_collapse",
        b"sys_all",
        b"sys_lag4",
        b"sys_lag3",
        b"sys_collapse",
    ]
    blob = b"".join(nm.ljust(16, b"\x00") for nm in spec_names)
    asm.add_rodata("_spec_name_tbl", blob, align=16)

    asm.label("_print_spec")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.mov(20, 0)  # SpecOut*
    asm.ldr(21, 20, SO_K)

    # SPEC=<name>
    asm.adr(0, "_k_spec")
    asm.bl("_write_cstr")
    asm.ldr(9, 20, SO_SPEC_IDX)
    asm.adr(0, "_spec_name_tbl")
    asm.add(0, 0, 9, shift_lsl=4)
    asm.bl("_write_cstr")
    asm.adr(0, "_k_nl")
    asm.bl("_write_cstr")

    for lbl, off in [
        ("_k_ndiff", SO_N_DIFF),
        ("_k_nlev", SO_N_LEV),
        ("_k_nfirms", SO_N_FIRMS),
        ("_k_k", SO_K),
        ("_k_l", SO_L),
        ("_k_s1r", SO_S1_RANK),
        ("_k_s2r", SO_S2_RANK),
        ("_k_df", SO_DF),
    ]:
        asm.adr(0, lbl)
        asm.bl("_write_cstr")
        asm.ldr(0, 20, off)
        asm.bl("_print_u64")
        asm.adr(0, "_k_nl")
        asm.bl("_write_cstr")

    for tag, lbl, base_off in [
        ("b1", "_k_b1", SO_B1),
        ("se1", "_k_se1", SO_SE1),
        ("b2", "_k_b2", SO_B2),
        ("se2u", "_k_se2u", SO_SE2_UNC),
        ("se2w", "_k_se2w", SO_SE2_WC),
    ]:
        asm.movz(22, 0)
        asm.add_imm(23, 20, base_off)
        asm.label(f"_ps_{tag}_lp")
        asm.cmp(22, 21)
        asm.b_cond("hs", f"_ps_{tag}_dn")
        asm.adr(0, lbl)
        asm.bl("_write_cstr")
        asm.mov(0, 22)
        asm.bl("_print_u64")
        asm.adr(0, "_k_eq")
        asm.bl("_write_cstr")
        asm.ldr_d_reg_lsl3(0, 23, 22)
        asm.bl("_print_f64_17")
        asm.adr(0, "_k_nl")
        asm.bl("_write_cstr")
        asm.add_imm(22, 22, 1)
        asm.b(f"_ps_{tag}_lp")
        asm.label(f"_ps_{tag}_dn")

    for lbl, off in [
        ("_k_hj", SO_HANSEN_J),
        ("_k_ar11", SO_AR1_1),
        ("_k_ar21", SO_AR2_1),
        ("_k_ar12", SO_AR1_2),
        ("_k_ar22", SO_AR2_2),
    ]:
        asm.adr(0, lbl)
        asm.bl("_write_cstr")
        asm.ldr_d(0, 20, off)
        asm.bl("_print_f64_17")
        asm.adr(0, "_k_nl")
        asm.bl("_write_cstr")

    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def build_xtabond2_arm64() -> dict:
    asm = Arm64Asm()

    # Rodata mode strings & sweep table
    mode_strings = [
        ("_m_diff", b"diff\x00"),
        ("_m_diff_all", b"diff_all\x00"),
        ("_m_diff_lag4", b"diff_lag4\x00"),
        ("_m_diff_lag3", b"diff_lag3\x00"),
        ("_m_diff_col", b"diff_collapse\x00"),
        ("_m_sys", b"sys\x00"),
        ("_m_sys_all", b"sys_all\x00"),
        ("_m_sys_lag4", b"sys_lag4\x00"),
        ("_m_sys_lag3", b"sys_lag3\x00"),
        ("_m_sys_col", b"sys_collapse\x00"),
        ("_m_sweep", b"sweep\x00"),
        ("_k_cms", b"COMPUTE_MS=\x00"),
    ]
    for lbl, raw in mode_strings:
        asm.add_rodata(lbl, raw, align=4)

    asm.add_f64_const("_c_1e3", 1000.0)

    # 8-entry sweep config table: 4 bytes each [is_sys, max_lag, collapse, 0]
    sweep_cfg = bytes([
        0, 0, 0, 0,  # 0: diff_all
        0, 4, 0, 0,  # 1: diff_lag4
        0, 3, 0, 0,  # 2: diff_lag3
        0, 0, 1, 0,  # 3: diff_collapse
        1, 0, 0, 0,  # 4: sys_all
        1, 4, 0, 0,  # 5: sys_lag4
        1, 3, 0, 0,  # 6: sys_lag3
        1, 0, 1, 0,  # 7: sys_collapse
    ])
    asm.add_rodata("_sweep_cfg_tbl", sweep_cfg, align=8)

    # ================= ENTRY POINT (_start) =================
    # macOS LC_MAIN passes argc in x0, argv in x1
    asm.label("_start")
    asm.mov(20, 0)  # argc
    asm.mov(21, 1)  # argv

    # Validate argc in {2, 3}
    asm.cmp_imm(20, 2)
    asm.b_cond("lo", "_exit_1")
    asm.cmp_imm(20, 3)
    asm.b_cond("hi", "_exit_1")

    # Parse mode -> x22 = start_spec_idx (0..7), x23 = n_specs (1 or 8)
    asm.movz(22, 0)
    asm.movz(23, 1)
    asm.cmp_imm(20, 2)
    asm.b_cond("eq", "_mode_parsed")

    asm.ldr(24, 21, 16)  # argv[2]
    mode_checks = [
        ("_m_diff", 0, 1),
        ("_m_diff_all", 0, 1),
        ("_m_diff_lag4", 1, 1),
        ("_m_diff_lag3", 2, 1),
        ("_m_diff_col", 3, 1),
        ("_m_sys", 4, 1),
        ("_m_sys_all", 4, 1),
        ("_m_sys_lag4", 5, 1),
        ("_m_sys_lag3", 6, 1),
        ("_m_sys_col", 7, 1),
        ("_m_sweep", 0, 8),
    ]
    for idx_m, (lbl, s_idx, n_sp) in enumerate(mode_checks):
        asm.mov(0, 24)
        asm.adr(1, lbl)
        asm.bl("_streq")
        asm.cbz(0, f"_mc_nx_{idx_m}")
        asm.movz(22, s_idx)
        asm.movz(23, n_sp)
        asm.b("_mode_parsed")
        asm.label(f"_mc_nx_{idx_m}")
    asm.b("_exit_1")

    asm.label("_mode_parsed")
    # Open & mmap argv[1] read-only (min size 64)
    asm.ldr(0, 21, 8)
    asm.movz(1, 64)
    asm.bl("_open_mmap_ro")  # x0=mapped, x1=file_size
    asm.mov(24, 0)  # x24 = mapped
    asm.mov(25, 1)  # x25 = file_size

    # Validate 64-byte header
    asm.ldr(9, 24, 0)  # magic
    asm.mov_imm64(10, MAGIC_U64)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_exit_2")
    asm.ldr(9, 24, 56)  # reserved
    asm.cbnz(9, "_exit_2")

    asm.ldr(10, 24, 8)   # G
    asm.ldr(11, 24, 16)  # T
    asm.ldr(12, 24, 24)  # P
    asm.ldr(13, 24, 32)  # K_exog
    asm.ldr(14, 24, 40)  # N_obs

    # Bounds checks on header dimensions
    asm.cmp_imm(10, 2)
    asm.b_cond("lo", "_exit_2")
    asm.mov_imm64(9, 200000)
    asm.cmp(10, 9)
    asm.b_cond("hi", "_exit_2")

    asm.cmp_imm(11, 4)
    asm.b_cond("lo", "_exit_2")
    asm.cmp_imm(11, 32)
    asm.b_cond("hi", "_exit_2")

    asm.cmp_imm(12, 1)
    asm.b_cond("lo", "_exit_2")
    asm.cmp_imm(12, 4)
    asm.b_cond("hi", "_exit_2")

    # Enforce T >= P + 2 (required for at least one differenced period and workspace upper bound)
    asm.add_imm(9, 12, 2)
    asm.cmp(11, 9)
    asm.b_cond("lo", "_exit_2")

    asm.cmp_imm(13, 1)
    asm.b_cond("lo", "_exit_2")
    asm.cmp_imm(13, 64)
    asm.b_cond("hi", "_exit_2")

    asm.cmp_imm(14, 2)
    asm.b_cond("lo", "_exit_2")
    asm.mov_imm64(9, 5000000)
    asm.cmp(14, 9)
    asm.b_cond("hi", "_exit_2")

    # Exact overflow-safe payload size check:
    # pad_u32 = (3 * N_obs) & 1
    # off_f = 64, off_t = 64 + 4*N, off_ok = 64 + 8*N, off_y = 64 + 4*(3*N + pad_u32)
    # off_x = off_y + 8*N, expected = off_x + 8*N*K_exog
    asm.movz(9, 3)
    asm.mul(15, 14, 9)  # 3 * N_obs
    asm.movz(9, 1)
    asm.and_reg(16, 15, 9)  # pad_u32
    asm.add(15, 15, 16)
    asm.lsl_imm(15, 15, 2)
    asm.add_imm(15, 15, 64)  # x15 = off_y
    asm.add(16, 15, 14, shift_lsl=3)  # x16 = off_x
    asm.mul(9, 14, 13)
    asm.add(9, 16, 9, shift_lsl=3)  # expected_size
    asm.cmp(25, 9)
    asm.b_cond("ne", "_exit_2")

    # Validate firm_id < G, time_idx < T, and IEEE-754 finiteness of y_raw & X_exog
    asm.add_imm(0, 24, 64)  # firm_id
    asm.add(1, 0, 14, shift_lsl=2)  # time_idx
    asm.add(2, 24, 15)  # y_raw
    asm.add(3, 24, 16)  # X_exog

    asm.movz(4, 0)  # r = 0..N_obs-1
    asm.label("_val_r")
    asm.cmp(4, 14)
    asm.b_cond("hs", "_val_ok")
    asm.ldr_w_reg_lsl2(5, 0, 4)
    asm.cmp(5, 10)
    asm.b_cond("hs", "_exit_3")
    asm.ldr_w_reg_lsl2(5, 1, 4)
    asm.cmp(5, 11)
    asm.b_cond("hs", "_exit_3")
    asm.ldr_reg_lsl3(5, 2, 4)
    asm.ubfx(5, 5, 52, 11)
    asm.cmp_imm(5, 0x7FF)
    asm.b_cond("eq", "_exit_3")
    asm.mul(6, 4, 13)
    asm.add(6, 3, 6, shift_lsl=3)
    asm.movz(7, 0)  # c = 0..K_exog-1
    asm.label("_val_c")
    asm.cmp(7, 13)
    asm.b_cond("hs", "_val_rn")
    asm.ldr_reg_lsl3(5, 6, 7)
    asm.ubfx(5, 5, 52, 11)
    asm.cmp_imm(5, 0x7FF)
    asm.b_cond("eq", "_exit_3")
    asm.add_imm(7, 7, 1)
    asm.b("_val_c")
    asm.label("_val_rn")
    asm.add_imm(4, 4, 1)
    asm.b("_val_r")

    # ================= WORKSPACE ALLOCATION (BEFORE TIMER!) =================
    asm.label("_val_ok")
    # Compute L_max, K_max, L_max_p, K_max_p, GT
    # max_diff_gmm = sum_{t=P+1}^{T-1} (t - 1)
    asm.movz(0, 0)
    asm.add_imm(1, 12, 1)
    asm.label("_lmax_lp")
    asm.cmp(1, 11)
    asm.b_cond("hs", "_lmax_dn")
    asm.sub_imm(2, 1, 1)
    asm.add(0, 0, 2)
    asm.add_imm(1, 1, 1)
    asm.b("_lmax_lp")
    asm.label("_lmax_dn")
    asm.sub_imm(1, 11, 2)  # T - 2
    asm.cmp(0, 1)
    asm.csel(0, 1, 0, "lo")  # max(uncollapsed_diff_gmm, T - 2)
    asm.add(0, 0, 1)
    asm.add(0, 0, 13)
    asm.add_imm(0, 0, 1)  # L_max

    asm.add(1, 12, 13)
    asm.add_imm(1, 1, 1)  # K_max

    asm.movz(9, 3)
    asm.neg(9, 9)
    asm.sub_imm(9, 9, 1)  # ~3
    asm.add_imm(26, 0, 3)
    asm.and_reg(26, 26, 9)  # x26 = L_max_p
    asm.add_imm(27, 1, 3)
    asm.and_reg(27, 27, 9)  # x27 = K_max_p
    asm.mul(28, 10, 11)  # x28 = GT

    # Compute total workspace size with 16-byte alignment helper
    def emit_add_aligned(acc_reg: int, sz_reg: int, tmp_reg: int) -> None:
        asm.add_imm(tmp_reg, sz_reg, 15)
        asm.lsr_imm(tmp_reg, tmp_reg, 4)
        asm.lsl_imm(tmp_reg, tmp_reg, 4)
        asm.add(acc_reg, acc_reg, tmp_reg)

    # Save off_y (x15) and off_x (x16) on stack
    asm.sub_imm(SP, SP, 32)
    asm.stp(15, 16, SP, 0)

    # Compute exact workspace bytes in x8
    asm.mov_imm64(8, CTX_HEADER_BYTES + 8 * SPEC_OUT_SIZE)
    # 2 * GT bytes (y_pres, e_ok)
    emit_add_aligned(8, 28, 9)
    emit_add_aligned(8, 28, 9)
    # GT * 8 (y_grid)
    asm.lsl_imm(0, 28, 3)
    emit_add_aligned(8, 0, 9)
    # GT * K_exog * 8 (X_grid)
    asm.mul(0, 28, 13)
    asm.lsl_imm(0, 0, 3)
    emit_add_aligned(8, 0, 9)
    # 3 * T * 4 + T (diff_ts, lev_ts, diff_off, lev_valid)
    asm.lsl_imm(0, 11, 2)
    for _ in range(3):
        emit_add_aligned(8, 0, 9)
    emit_add_aligned(8, 11, 9)
    # 2 * (2*T*8) (y_i, e_i)
    asm.lsl_imm(0, 11, 4)
    emit_add_aligned(8, 0, 9)
    emit_add_aligned(8, 0, 9)
    # 2*T*K_max_p*8 (X_i)
    asm.mul(0, 11, 27)
    asm.lsl_imm(0, 0, 4)
    emit_add_aligned(8, 0, 9)
    # 2 * (2*T*L_max_p*8) (Z_i, HZ_i)
    asm.mul(0, 11, 26)
    asm.lsl_imm(0, 0, 4)
    emit_add_aligned(8, 0, 9)
    emit_add_aligned(8, 0, 9)
    # 6 * L_max_p^2 * 8 (S1, W1, S2, W2, J_work, J_VT)
    asm.mul(0, 26, 26)
    asm.lsl_imm(0, 0, 3)
    for _ in range(6):
        emit_add_aligned(8, 0, 9)
    # 8 * L_max_p * 8 (J_eig, J_scale, Zy, Ze2, w_vec, u_tmp, Ze_we1, Ze_we2)
    asm.lsl_imm(0, 26, 3)
    for _ in range(8):
        emit_add_aligned(8, 0, 9)
    # 3 * L_max_p * K_max_p * 8 (ZX, WZX, D_inner) + 3 * K_max_p * L_max_p * 8 (A1_proj, A2_proj, A1_S2)
    asm.mul(0, 26, 27)
    asm.lsl_imm(0, 0, 3)
    for _ in range(6):
        emit_add_aligned(8, 0, 9)
    # 7 * K_max_p^2 * 8 (B_mat, B_inv, V1, V2, V_W, D_mat, tmpKK)
    asm.mul(0, 27, 27)
    asm.lsl_imm(0, 0, 3)
    for _ in range(7):
        emit_add_aligned(8, 0, 9)
    # G * L_max_p * 8 (U)
    asm.mul(0, 10, 26)
    asm.lsl_imm(0, 0, 3)
    emit_add_aligned(8, 0, 9)
    # 5 * K_max_p * 8 (v_tmp, wX1, wX2, b1_pad, b2_pad)
    asm.lsl_imm(0, 27, 3)
    for _ in range(5):
        emit_add_aligned(8, 0, 9)
    # Extra page margin (4096 = 1 << 12)
    asm.add_imm(8, 8, 1, shift12=True)
    asm.str(8, SP, 16)  # save ws_bytes

    # Allocate anonymous RW memory via SYS_mmap (checks carry flag -> exit 6)
    emit_mmap_anon(asm, size_reg=8, dst_reg=19, err_code=6)

    # Populate context scalars at [x19]
    asm.ldr(10, 24, 8)   # G
    asm.ldr(11, 24, 16)  # T
    asm.ldr(12, 24, 24)  # P
    asm.ldr(13, 24, 32)  # K_exog
    asm.ldr(14, 24, 40)  # N_obs
    asm.str(10, 19, CTX_G)
    asm.str(11, 19, CTX_T)
    asm.str(12, 19, CTX_P)
    asm.str(13, 19, CTX_KEXOG)
    asm.str(14, 19, CTX_NOBS)
    asm.str(28, 19, CTX_GT)
    asm.str(26, 19, CTX_LMAXP)
    asm.str(27, 19, CTX_KMAXP)

    # Carve pointers sequentially starting at cur = x19 + CTX_HEADER_BYTES
    asm.add_imm(7, 19, CTX_HEADER_BYTES)

    def emit_carve(ctx_off: int, sz_reg: int) -> None:
        asm.str(7, 19, ctx_off)
        emit_add_aligned(7, sz_reg, 9)

    asm.mov_imm64(0, 8 * SPEC_OUT_SIZE)
    emit_carve(CTX_RESULTS, 0)
    emit_carve(CTX_YPRES, 28)
    emit_carve(CTX_EOK, 28)
    asm.lsl_imm(0, 28, 3)
    emit_carve(CTX_YGRID, 0)
    asm.mul(0, 28, 13)
    asm.lsl_imm(0, 0, 3)
    emit_carve(CTX_XGRID, 0)
    asm.lsl_imm(0, 11, 2)
    emit_carve(CTX_DIFF_TS, 0)
    emit_carve(CTX_LEV_TS, 0)
    emit_carve(CTX_DIFF_OFF, 0)
    emit_carve(CTX_LEV_VALID, 11)
    asm.lsl_imm(0, 11, 4)
    emit_carve(CTX_YI, 0)
    emit_carve(CTX_EI, 0)
    asm.mul(0, 11, 27)
    asm.lsl_imm(0, 0, 4)
    emit_carve(CTX_XI, 0)
    asm.mul(0, 11, 26)
    asm.lsl_imm(0, 0, 4)
    emit_carve(CTX_ZI, 0)
    emit_carve(CTX_HZI, 0)
    asm.mul(0, 26, 26)
    asm.lsl_imm(0, 0, 3)
    for c_off in (CTX_S1, CTX_W1, CTX_S2, CTX_W2, CTX_JWORK, CTX_JVT):
        emit_carve(c_off, 0)
    asm.lsl_imm(0, 26, 3)
    for c_off in (CTX_JEIG, CTX_JSCALE, CTX_ZY, CTX_ZE2, CTX_WVEC, CTX_UTMP, CTX_ZEWE1, CTX_ZEWE2):
        emit_carve(c_off, 0)
    asm.mul(0, 26, 27)
    asm.lsl_imm(0, 0, 3)
    for c_off in (CTX_ZX, CTX_WZX, CTX_DINNER, CTX_A1P, CTX_A2P, CTX_A1S2):
        emit_carve(c_off, 0)
    asm.mul(0, 27, 27)
    asm.lsl_imm(0, 0, 3)
    for c_off in (CTX_BMAT, CTX_BINV, CTX_V1, CTX_V2, CTX_VW, CTX_DMAT, CTX_TMPKK):
        emit_carve(c_off, 0)
    asm.mul(0, 10, 26)
    asm.lsl_imm(0, 0, 3)
    emit_carve(CTX_U, 0)
    asm.lsl_imm(0, 27, 3)
    for c_off in (CTX_VTMP, CTX_WX1, CTX_WX2, CTX_B1PAD, CTX_B2PAD):
        emit_carve(c_off, 0)

    # ================= START HARDWARE COMPUTE TIMER (CNTVCT_EL0) =================
    emit_isb(asm)
    emit_mrs_cntvct(asm, 26)  # x26 = t0 (cycles)

    # Unpack raw panel observations into per-firm grids (reject duplicates -> exit 3)
    asm.ldr(0, 19, CTX_YPRES)
    asm.mov(1, 28)
    asm.bl("_neon_zero")
    asm.ldr(0, 19, CTX_EOK)
    asm.mov(1, 28)
    asm.bl("_neon_zero")

    asm.ldp(15, 16, SP, 0)  # off_y, off_x
    asm.ldr(11, 19, CTX_T)
    asm.ldr(13, 19, CTX_KEXOG)
    asm.ldr(14, 19, CTX_NOBS)

    asm.add_imm(0, 24, 64)            # firm_id
    asm.add(1, 0, 14, shift_lsl=2)    # time_idx
    asm.add(2, 1, 14, shift_lsl=2)    # exog_ok
    asm.add(3, 24, 15)                # y_raw
    asm.add(4, 24, 16)                # X_exog

    asm.ldr(5, 19, CTX_YPRES)
    asm.ldr(6, 19, CTX_EOK)
    asm.ldr(7, 19, CTX_YGRID)
    asm.ldr(8, 19, CTX_XGRID)

    asm.movz(9, 0)  # r = 0..N_obs-1
    asm.label("_unp_r")
    asm.cmp(9, 14)
    asm.b_cond("hs", "_unp_done")
    asm.ldr_w_reg_lsl2(10, 0, 9)  # g
    asm.ldr_w_reg_lsl2(12, 1, 9)  # t
    asm.mul(10, 10, 11)
    asm.add(10, 10, 12)  # pos = g * T + t
    asm.ldrb_reg(12, 5, 10)
    asm.cbnz(12, "_exit_3")  # duplicate (firm, time)
    asm.movz(12, 1)
    asm.strb_reg(12, 5, 10)

    asm.ldr_w_reg_lsl2(12, 2, 9)
    asm.cmp_imm(12, 0)
    asm.movz(15, 1)
    asm.movz(16, 0)
    asm.csel(12, 15, 16, "ne")
    asm.strb_reg(12, 6, 10)

    asm.ldr_d_reg_lsl3(0, 3, 9)
    asm.str_d_reg_lsl3(0, 7, 10)

    asm.mul(15, 9, 13)
    asm.add(15, 4, 15, shift_lsl=3)   # &X_exog[r, 0]
    asm.mul(16, 10, 13)
    asm.add(16, 8, 16, shift_lsl=3)   # &X_grid[pos, 0]
    asm.movz(12, 0)
    asm.label("_unp_c")
    asm.cmp(12, 13)
    asm.b_cond("hs", "_unp_rn")
    asm.ldr_d_reg_lsl3(0, 15, 12)
    asm.str_d_reg_lsl3(0, 16, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_unp_c")
    asm.label("_unp_rn")
    asm.add_imm(9, 9, 1)
    asm.b("_unp_r")

    # ================= EXECUTE SPECS (1 or 8) =================
    asm.label("_unp_done")
    asm.movz(27, 0)  # s = 0..n_specs-1
    asm.label("_main_spec_lp")
    asm.cmp(27, 23)
    asm.b_cond("hs", "_main_timer_stop")
    asm.add(0, 22, 27)  # spec_idx = start_idx + s
    asm.adr(9, "_sweep_cfg_tbl")
    asm.add(9, 9, 0, shift_lsl=2)  # &cfg[spec_idx]
    asm.ldrb(1, 9, 0)  # is_sys
    asm.ldrb(2, 9, 1)  # max_lag
    asm.ldrb(3, 9, 2)  # collapse
    asm.mov_imm64(10, SPEC_OUT_SIZE)
    asm.mul(4, 27, 10)
    asm.ldr(11, 19, CTX_RESULTS)
    asm.add(4, 11, 4)  # out_ptr
    asm.bl("_run_spec")
    asm.cbz(0, "_main_spec_nx")
    # Exit with error code rc in x0
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)
    asm.label("_main_spec_nx")
    asm.add_imm(27, 27, 1)
    asm.b("_main_spec_lp")

    # ================= STOP HARDWARE COMPUTE TIMER =================
    asm.label("_main_timer_stop")
    emit_isb(asm)
    emit_mrs_cntvct(asm, 27)  # t1
    emit_mrs_cntfrq(asm, 28)  # freq
    asm.sub(9, 27, 26)
    asm.ucvtf_d_x(8, 9)
    asm.ldr_d_lit(9, "_c_1e3")
    asm.fmul_d(8, 8, 9)
    asm.ucvtf_d_x(9, 28)
    asm.fdiv_d(8, 8, 9)  # d8 = compute_ms

    # ================= PRINT ALL RESULTS =================
    asm.movz(27, 0)
    asm.label("_main_pr_lp")
    asm.cmp(27, 23)
    asm.b_cond("hs", "_main_pr_ms")
    asm.mov_imm64(10, SPEC_OUT_SIZE)
    asm.mul(0, 27, 10)
    asm.ldr(11, 19, CTX_RESULTS)
    asm.add(0, 11, 0)
    asm.bl("_print_spec")
    asm.add_imm(27, 27, 1)
    asm.b("_main_pr_lp")

    asm.label("_main_pr_ms")
    asm.adr(0, "_k_cms")
    asm.bl("_write_cstr")
    asm.fmov_d(0, 8)
    asm.bl("_print_f64_6")
    asm.adr(0, "_k_nl")
    asm.bl("_write_cstr")

    # Clean munmap of workspace & input file, then exit(0)
    asm.mov(0, 19)
    asm.ldr(1, SP, 16)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    asm.mov(0, 24)
    asm.mov(1, 25)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    emit_exit(asm, 0)

    asm.label("_exit_1")
    emit_exit(asm, 1)
    asm.label("_exit_2")
    emit_exit(asm, 2)
    asm.label("_exit_3")
    emit_exit(asm, 3)

    # ================= SUBROUTINES =================
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_cstr(asm)
    emit_streq(asm)
    emit_print_u64_subroutine(asm)
    emit_print_f64_17_subroutine(asm)
    emit_print_f64_6_subroutine(asm)
    emit_neon_primitives(asm)
    emit_sym_pinv_subroutine(asm)
    emit_assemble_firm_subroutine(asm)
    emit_run_spec_subroutine(asm)
    emit_print_spec_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, OUT_BIN, identifier="xtabond2_arm64")


if __name__ == "__main__":
    info = build_xtabond2_arm64()
    print(
        f"Emitted {info['binary']}: {info['total_bytes']} bytes "
        f"({info['instruction_count']} instructions, {info['rodata_bytes']} B rodata, "
        f"sha256={info['sha256'][:16]}...)"
    )

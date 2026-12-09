#ifndef HEADER_fd_src_ballet_mldsa_avx512_fd_mldsa_poly_h
#define HEADER_fd_src_ballet_mldsa_avx512_fd_mldsa_poly_h

#include "../fd_mldsa_private.h"
#include "fd_mldsa_tables.h"
#include "../../../util/simd/fd_sse.h"
#include "../../../util/simd/fd_avx.h"
#include "../../../util/simd/fd_avx512.h"

/* Merge the upper 32 bits of each 64-bit lane of lo (into even 32-bit
   lanes) and hi (into odd 32-bit lanes) in a single vmovshdup {%k1}. */

static inline wwi_t
fd_mldsa512_merge_hi32( wwl_t lo,
                        wwl_t hi ) {
  return _mm512_castps_si512(
    _mm512_mask_movehdup_ps( _mm512_castsi512_ps( hi ), (__mmask16)0x5555, _mm512_castsi512_ps( lo ) ) );
}

/* 16-wide 32-bit Shoup modular multiplication for q = 8380417:
   given z centered in [-(q-1)/2, (q-1)/2] and z_sh = round(z*2^32/q),
   computes r = a*z - floor(a*z_sh/2^32)*q in [-0.02*q, 1.02*q] for
   |a| <= 16*q.
   _same variant assumes even and odd 32-bit lanes of z_sh are equal
   (true for all broadcasts and NTT/INTT layers 1..7). */

static inline wwi_t
fd_mldsa512_shoup_mul_same( wwi_t a,
                            wwi_t z,
                            wwi_t z_sh,
                            wwi_t vq ) {
  wwl_t a_hi  = wwv_shr( a, 32 );
  wwl_t qh_lo = wwl_mul_ll( a,    z_sh );
  wwl_t qh_hi = wwl_mul_ll( a_hi, z_sh );
  wwi_t qh    = fd_mldsa512_merge_hi32( qh_lo, qh_hi );
  return wwi_sub( wwi_mul( a, z ), wwi_mul( qh, vq ) );
}

static inline wwi_t
fd_mldsa512_shoup_mul_vec( wwi_t a,
                           wwi_t z,
                           wwi_t z_sh,
                           wwi_t vq ) {
  wwl_t a_hi  = wwv_shr( a,    32 );
  wwl_t z_hi  = wwv_shr( z_sh, 32 );
  wwl_t qh_lo = wwl_mul_ll( a,    z_sh );
  wwl_t qh_hi = wwl_mul_ll( a_hi, z_hi );
  wwi_t qh    = fd_mldsa512_merge_hi32( qh_lo, qh_hi );
  return wwi_sub( wwi_mul( a, z ), wwi_mul( qh, vq ) );
}

/* 16-wide centered reduction modulo q: maps |a| < 2^31 - 2^22 to
   |r| < 0.75*q (for |a| <= 32*q, |r| < 0.55*q). */

static inline wwi_t
fd_mldsa512_reduce32( wwi_t a,
                      wwi_t vq ) {
  wwi_t t = wwi_shr( wwi_add( a, wwi_bcast( 1 << 22 ) ), 23 );
  return wwi_sub( a, wwi_mul( t, vq ) );
}

/* 16-wide canonicalize from (-q, 2*q) into [0, q-1]. */

static inline wwi_t
fd_mldsa512_caddsubq( wwi_t a,
                      wwi_t vq ) {
  a = wwi_add_if( wwi_lt( a, wwi_zero() ), a, vq, a );
  a = wwi_sub_if( wwi_ge( a, vq         ), a, vq, a );
  return a;
}

#define FD_MLDSA512_SCT_SAME( u, v, zv, zshv, vq ) do {                 \
    wwi_t _t = fd_mldsa512_shoup_mul_same( (v), (zv), (zshv), (vq) );   \
    (v) = wwi_sub( (u), _t );                                           \
    (u) = wwi_add( (u), _t );                                           \
  } while(0)

#define FD_MLDSA512_SCT_VEC( u, v, zv, zshv, vq ) do {                  \
    wwi_t _t = fd_mldsa512_shoup_mul_vec( (v), (zv), (zshv), (vq) );    \
    (v) = wwi_sub( (u), _t );                                           \
    (u) = wwi_add( (u), _t );                                           \
  } while(0)

#define FD_MLDSA512_SGS_SAME( u, v, zv, zshv, vq ) do {                 \
    wwi_t _d = wwi_sub( (u), (v) );                                     \
    (u) = wwi_add( (u), (v) );                                          \
    (v) = fd_mldsa512_shoup_mul_same( _d, (zv), (zshv), (vq) );         \
  } while(0)

#define FD_MLDSA512_SGS_VEC( u, v, zv, zshv, vq ) do {                  \
    wwi_t _d = wwi_sub( (u), (v) );                                     \
    (u) = wwi_add( (u), (v) );                                          \
    (v) = fd_mldsa512_shoup_mul_vec( _d, (zv), (zshv), (vq) );          \
  } while(0)

/* Zero-spill 16-ZMM 8-layer AVX-512 Shoup Forward NTT (FIPS 204 Alg 41).
   Outputs in permuted NTT order (omitting the final 16 vpermi2d
   unpermutes; matched by fd_mldsa512_intt_from_mont and
   fd_mldsa512_perm_store for A_hat).
   Input: |coeff| <= q; Output: |coeff| < 9.2*q. */

static inline void
fd_mldsa512_ntt( fd_mldsa_poly_t * p ) {
  wwi_t const vq = wwi_bcast( FD_MLDSA_Q );

  wwi_t r0  = wwi_ld( p->coeff +   0 ); wwi_t r1  = wwi_ld( p->coeff +  16 );
  wwi_t r2  = wwi_ld( p->coeff +  32 ); wwi_t r3  = wwi_ld( p->coeff +  48 );
  wwi_t r4  = wwi_ld( p->coeff +  64 ); wwi_t r5  = wwi_ld( p->coeff +  80 );
  wwi_t r6  = wwi_ld( p->coeff +  96 ); wwi_t r7  = wwi_ld( p->coeff + 112 );
  wwi_t r8  = wwi_ld( p->coeff + 128 ); wwi_t r9  = wwi_ld( p->coeff + 144 );
  wwi_t r10 = wwi_ld( p->coeff + 160 ); wwi_t r11 = wwi_ld( p->coeff + 176 );
  wwi_t r12 = wwi_ld( p->coeff + 192 ); wwi_t r13 = wwi_ld( p->coeff + 208 );
  wwi_t r14 = wwi_ld( p->coeff + 224 ); wwi_t r15 = wwi_ld( p->coeff + 240 );

  /* Layer 1 (len = 128) */
  {
    wwi_t z = wwi_bcast( FD_MLDSA_Z1 ), zs = wwi_bcast( FD_MLDSA_ZS1 );
    FD_MLDSA512_SCT_SAME( r0, r8,  z, zs, vq ); FD_MLDSA512_SCT_SAME( r1, r9,  z, zs, vq );
    FD_MLDSA512_SCT_SAME( r2, r10, z, zs, vq ); FD_MLDSA512_SCT_SAME( r3, r11, z, zs, vq );
    FD_MLDSA512_SCT_SAME( r4, r12, z, zs, vq ); FD_MLDSA512_SCT_SAME( r5, r13, z, zs, vq );
    FD_MLDSA512_SCT_SAME( r6, r14, z, zs, vq ); FD_MLDSA512_SCT_SAME( r7, r15, z, zs, vq );
  }

  /* Layer 2 (len = 64) */
  {
    wwi_t z2 = wwi_bcast( FD_MLDSA_Z2 ), zs2 = wwi_bcast( FD_MLDSA_ZS2 );
    wwi_t z3 = wwi_bcast( FD_MLDSA_Z3 ), zs3 = wwi_bcast( FD_MLDSA_ZS3 );
    FD_MLDSA512_SCT_SAME( r0,  r4,  z2, zs2, vq ); FD_MLDSA512_SCT_SAME( r1,  r5,  z2, zs2, vq );
    FD_MLDSA512_SCT_SAME( r2,  r6,  z2, zs2, vq ); FD_MLDSA512_SCT_SAME( r3,  r7,  z2, zs2, vq );
    FD_MLDSA512_SCT_SAME( r8,  r12, z3, zs3, vq ); FD_MLDSA512_SCT_SAME( r9,  r13, z3, zs3, vq );
    FD_MLDSA512_SCT_SAME( r10, r14, z3, zs3, vq ); FD_MLDSA512_SCT_SAME( r11, r15, z3, zs3, vq );
  }

  /* Layer 3 (len = 32) */
  {
    wwi_t z4 = wwi_bcast( FD_MLDSA_Z4 ), zs4 = wwi_bcast( FD_MLDSA_ZS4 );
    wwi_t z5 = wwi_bcast( FD_MLDSA_Z5 ), zs5 = wwi_bcast( FD_MLDSA_ZS5 );
    wwi_t z6 = wwi_bcast( FD_MLDSA_Z6 ), zs6 = wwi_bcast( FD_MLDSA_ZS6 );
    wwi_t z7 = wwi_bcast( FD_MLDSA_Z7 ), zs7 = wwi_bcast( FD_MLDSA_ZS7 );
    FD_MLDSA512_SCT_SAME( r0,  r2,  z4, zs4, vq ); FD_MLDSA512_SCT_SAME( r1,  r3,  z4, zs4, vq );
    FD_MLDSA512_SCT_SAME( r4,  r6,  z5, zs5, vq ); FD_MLDSA512_SCT_SAME( r5,  r7,  z5, zs5, vq );
    FD_MLDSA512_SCT_SAME( r8,  r10, z6, zs6, vq ); FD_MLDSA512_SCT_SAME( r9,  r11, z6, zs6, vq );
    FD_MLDSA512_SCT_SAME( r12, r14, z7, zs7, vq ); FD_MLDSA512_SCT_SAME( r13, r15, z7, zs7, vq );
  }

  /* Layer 4 (len = 16, m = 8..15) */
  FD_MLDSA512_SCT_SAME( r0,  r1,  wwi_bcast( FD_MLDSA_Z8  ), wwi_bcast( FD_MLDSA_ZS8  ), vq );
  FD_MLDSA512_SCT_SAME( r2,  r3,  wwi_bcast( FD_MLDSA_Z9  ), wwi_bcast( FD_MLDSA_ZS9  ), vq );
  FD_MLDSA512_SCT_SAME( r4,  r5,  wwi_bcast( FD_MLDSA_Z10 ), wwi_bcast( FD_MLDSA_ZS10 ), vq );
  FD_MLDSA512_SCT_SAME( r6,  r7,  wwi_bcast( FD_MLDSA_Z11 ), wwi_bcast( FD_MLDSA_ZS11 ), vq );
  FD_MLDSA512_SCT_SAME( r8,  r9,  wwi_bcast( FD_MLDSA_Z12 ), wwi_bcast( FD_MLDSA_ZS12 ), vq );
  FD_MLDSA512_SCT_SAME( r10, r11, wwi_bcast( FD_MLDSA_Z13 ), wwi_bcast( FD_MLDSA_ZS13 ), vq );
  FD_MLDSA512_SCT_SAME( r12, r13, wwi_bcast( FD_MLDSA_Z14 ), wwi_bcast( FD_MLDSA_ZS14 ), vq );
  FD_MLDSA512_SCT_SAME( r14, r15, wwi_bcast( FD_MLDSA_Z15 ), wwi_bcast( FD_MLDSA_ZS15 ), vq );

  /* Layer 5 (len = 8) — broadcast 2 distinct scalar twiddles per vector (saves 1 KB L1d!) */
#define FD_MLDSA512_NTT_L5( ra, rb, b ) do {                                            \
    wwi_t _u  = wwi_pack_halves( (ra), 0, (rb), 0 );                                    \
    wwi_t _v  = wwi_pack_halves( (ra), 1, (rb), 1 );                                    \
    wwi_t _z  = _mm512_mask_set1_epi32( wwi_bcast( fd_mldsa_ntt_z5 [ b ][ 0 ] ), 0xFF00U, fd_mldsa_ntt_z5 [ b ][ 8 ] ); \
    wwi_t _zs = _mm512_mask_set1_epi32( wwi_bcast( fd_mldsa_ntt_zs5[ b ][ 0 ] ), 0xFF00U, fd_mldsa_ntt_zs5[ b ][ 8 ] ); \
    FD_MLDSA512_SCT_SAME( _u, _v, _z, _zs, vq );                                        \
    (ra) = _u; (rb) = _v;                                                               \
  } while(0)
  FD_MLDSA512_NTT_L5( r0,  r1,  0UL ); FD_MLDSA512_NTT_L5( r2,  r3,  1UL );
  FD_MLDSA512_NTT_L5( r4,  r5,  2UL ); FD_MLDSA512_NTT_L5( r6,  r7,  3UL );
  FD_MLDSA512_NTT_L5( r8,  r9,  4UL ); FD_MLDSA512_NTT_L5( r10, r11, 5UL );
  FD_MLDSA512_NTT_L5( r12, r13, 6UL ); FD_MLDSA512_NTT_L5( r14, r15, 7UL );
#undef FD_MLDSA512_NTT_L5

  /* Layer 6 (len = 4) */
#define FD_MLDSA512_NTT_L6( ra, rb, b ) do {                                            \
    wwi_t _u = _mm512_shuffle_i32x4( (ra), (rb), 0x88 );                                \
    wwi_t _v = _mm512_shuffle_i32x4( (ra), (rb), 0xDD );                                \
    FD_MLDSA512_SCT_SAME( _u, _v, wwi_ld( fd_mldsa_ntt_z6[ b ] ), wwi_ld( fd_mldsa_ntt_zs6[ b ] ), vq ); \
    (ra) = _u; (rb) = _v;                                                               \
  } while(0)
  FD_MLDSA512_NTT_L6( r0,  r1,  0UL ); FD_MLDSA512_NTT_L6( r2,  r3,  1UL );
  FD_MLDSA512_NTT_L6( r4,  r5,  2UL ); FD_MLDSA512_NTT_L6( r6,  r7,  3UL );
  FD_MLDSA512_NTT_L6( r8,  r9,  4UL ); FD_MLDSA512_NTT_L6( r10, r11, 5UL );
  FD_MLDSA512_NTT_L6( r12, r13, 6UL ); FD_MLDSA512_NTT_L6( r14, r15, 7UL );
#undef FD_MLDSA512_NTT_L6

  /* Layer 7 (len = 2) */
#define FD_MLDSA512_NTT_L7( ra, rb, b ) do {                                            \
    wwi_t _u = wwv_unpacklo( (ra), (rb) );                                              \
    wwi_t _v = wwv_unpackhi( (ra), (rb) );                                              \
    FD_MLDSA512_SCT_SAME( _u, _v, wwi_ld( fd_mldsa_ntt_z7[ b ] ), wwi_ld( fd_mldsa_ntt_zs7[ b ] ), vq ); \
    (ra) = _u; (rb) = _v;                                                               \
  } while(0)
  FD_MLDSA512_NTT_L7( r0,  r1,  0UL ); FD_MLDSA512_NTT_L7( r2,  r3,  1UL );
  FD_MLDSA512_NTT_L7( r4,  r5,  2UL ); FD_MLDSA512_NTT_L7( r6,  r7,  3UL );
  FD_MLDSA512_NTT_L7( r8,  r9,  4UL ); FD_MLDSA512_NTT_L7( r10, r11, 5UL );
  FD_MLDSA512_NTT_L7( r12, r13, 6UL ); FD_MLDSA512_NTT_L7( r14, r15, 7UL );
#undef FD_MLDSA512_NTT_L7

  /* Layer 8 (len = 1) + store in permuted NTT order */
#define FD_MLDSA512_NTT_L8( ra, rb, b ) do {                                            \
    wwi_t _u = wwi_shuffle_even( (ra), (rb) );                                          \
    wwi_t _v = wwi_shuffle_odd ( (ra), (rb) );                                          \
    FD_MLDSA512_SCT_VEC ( _u, _v, wwi_ld( fd_mldsa_ntt_z8[ b ] ), wwi_ld( fd_mldsa_ntt_zs8[ b ] ), vq ); \
    wwi_st( p->coeff + 16UL*(2UL*(b)      ), _u );                                      \
    wwi_st( p->coeff + 16UL*(2UL*(b) + 1UL), _v );                                      \
  } while(0)
  FD_MLDSA512_NTT_L8( r0,  r1,  0UL ); FD_MLDSA512_NTT_L8( r2,  r3,  1UL );
  FD_MLDSA512_NTT_L8( r4,  r5,  2UL ); FD_MLDSA512_NTT_L8( r6,  r7,  3UL );
  FD_MLDSA512_NTT_L8( r8,  r9,  4UL ); FD_MLDSA512_NTT_L8( r10, r11, 5UL );
  FD_MLDSA512_NTT_L8( r12, r13, 6UL ); FD_MLDSA512_NTT_L8( r14, r15, 7UL );
#undef FD_MLDSA512_NTT_L8
}

/* Zero-spill 16-ZMM 8-layer AVX-512 Shoup Inverse NTT (FIPS 204 Alg 42)
   combined with Montgomery unscaling (Layer 1 fused with 256^-1 * R).
   Input: |coeff| < 2*q in permuted NTT order.
   Full layer-by-layer schedule for 8x ILP with 0 spills, and only 4
   reduce32 calls (on r0, r4, r8, r12 after Layer 3).
   Output: standard order, coefficients in [-131000, q + 131000]. */

static inline void
fd_mldsa512_intt_from_mont( fd_mldsa_poly_t * p ) {
  wwi_t const vq = wwi_bcast( FD_MLDSA_Q );

  wwi_t r0  = wwi_ld( p->coeff +   0 ); wwi_t r1  = wwi_ld( p->coeff +  16 );
  wwi_t r2  = wwi_ld( p->coeff +  32 ); wwi_t r3  = wwi_ld( p->coeff +  48 );
  wwi_t r4  = wwi_ld( p->coeff +  64 ); wwi_t r5  = wwi_ld( p->coeff +  80 );
  wwi_t r6  = wwi_ld( p->coeff +  96 ); wwi_t r7  = wwi_ld( p->coeff + 112 );
  wwi_t r8  = wwi_ld( p->coeff + 128 ); wwi_t r9  = wwi_ld( p->coeff + 144 );
  wwi_t r10 = wwi_ld( p->coeff + 160 ); wwi_t r11 = wwi_ld( p->coeff + 176 );
  wwi_t r12 = wwi_ld( p->coeff + 192 ); wwi_t r13 = wwi_ld( p->coeff + 208 );
  wwi_t r14 = wwi_ld( p->coeff + 224 ); wwi_t r15 = wwi_ld( p->coeff + 240 );

  /* Layer 8 (len = 1) */
#define FD_MLDSA512_INTT_L8( ra, rb, b ) do {                                           \
    FD_MLDSA512_SGS_VEC ( (ra), (rb), wwi_ld( fd_mldsa_intt_z8[ b ] ), wwi_ld( fd_mldsa_intt_zs8[ b ] ), vq ); \
    wwi_t _u = wwi_unpacklo( (ra), (rb) );                                              \
    wwi_t _v = wwi_unpackhi( (ra), (rb) );                                              \
    (ra) = _u; (rb) = _v;                                                               \
  } while(0)
  FD_MLDSA512_INTT_L8( r0,  r1,  0UL ); FD_MLDSA512_INTT_L8( r2,  r3,  1UL );
  FD_MLDSA512_INTT_L8( r4,  r5,  2UL ); FD_MLDSA512_INTT_L8( r6,  r7,  3UL );
  FD_MLDSA512_INTT_L8( r8,  r9,  4UL ); FD_MLDSA512_INTT_L8( r10, r11, 5UL );
  FD_MLDSA512_INTT_L8( r12, r13, 6UL ); FD_MLDSA512_INTT_L8( r14, r15, 7UL );
#undef FD_MLDSA512_INTT_L8

  /* Layer 7 (len = 2) */
#define FD_MLDSA512_INTT_L7( ra, rb, b ) do {                                           \
    FD_MLDSA512_SGS_SAME( (ra), (rb), wwi_ld( fd_mldsa_intt_z7[ b ] ), wwi_ld( fd_mldsa_intt_zs7[ b ] ), vq ); \
    wwi_t _u = wwv_unpacklo( (ra), (rb) );                                              \
    wwi_t _v = wwv_unpackhi( (ra), (rb) );                                              \
    (ra) = _u; (rb) = _v;                                                               \
  } while(0)
  FD_MLDSA512_INTT_L7( r0,  r1,  0UL ); FD_MLDSA512_INTT_L7( r2,  r3,  1UL );
  FD_MLDSA512_INTT_L7( r4,  r5,  2UL ); FD_MLDSA512_INTT_L7( r6,  r7,  3UL );
  FD_MLDSA512_INTT_L7( r8,  r9,  4UL ); FD_MLDSA512_INTT_L7( r10, r11, 5UL );
  FD_MLDSA512_INTT_L7( r12, r13, 6UL ); FD_MLDSA512_INTT_L7( r14, r15, 7UL );
#undef FD_MLDSA512_INTT_L7

  /* Layer 6 (len = 4) */
#define FD_MLDSA512_INTT_L6( ra, rb, b ) do {                                           \
    FD_MLDSA512_SGS_SAME( (ra), (rb), wwi_ld( fd_mldsa_intt_z6[ b ] ), wwi_ld( fd_mldsa_intt_zs6[ b ] ), vq ); \
    wwi_t _u = _mm512_shuffle_i32x4( (ra), (rb), 0x44 );                                \
    wwi_t _v = _mm512_shuffle_i32x4( (ra), (rb), 0xEE );                                \
    (ra) = _u; (rb) = _v;                                                               \
  } while(0)
  FD_MLDSA512_INTT_L6( r0,  r1,  0UL ); FD_MLDSA512_INTT_L6( r2,  r3,  1UL );
  FD_MLDSA512_INTT_L6( r4,  r5,  2UL ); FD_MLDSA512_INTT_L6( r6,  r7,  3UL );
  FD_MLDSA512_INTT_L6( r8,  r9,  4UL ); FD_MLDSA512_INTT_L6( r10, r11, 5UL );
  FD_MLDSA512_INTT_L6( r12, r13, 6UL ); FD_MLDSA512_INTT_L6( r14, r15, 7UL );
#undef FD_MLDSA512_INTT_L6

  /* Layer 5 (len = 8) — broadcast 2 distinct scalar twiddles per vector (mask 0xF0F0!) */
#define FD_MLDSA512_INTT_L5( ra, rb, b ) do {                                           \
    wwi_t _z  = _mm512_mask_set1_epi32( wwi_bcast( fd_mldsa_intt_z5 [ b ][ 0 ] ), 0xF0F0U, fd_mldsa_intt_z5 [ b ][ 4 ] ); \
    wwi_t _zs = _mm512_mask_set1_epi32( wwi_bcast( fd_mldsa_intt_zs5[ b ][ 0 ] ), 0xF0F0U, fd_mldsa_intt_zs5[ b ][ 4 ] ); \
    FD_MLDSA512_SGS_SAME( (ra), (rb), _z, _zs, vq );                                    \
    wwi_t _u = _mm512_shuffle_i32x4( (ra), (rb), 0x88 );                                \
    wwi_t _v = _mm512_shuffle_i32x4( (ra), (rb), 0xDD );                                \
    (ra) = _u; (rb) = _v;                                                               \
  } while(0)
  FD_MLDSA512_INTT_L5( r0,  r1,  0UL ); FD_MLDSA512_INTT_L5( r2,  r3,  1UL );
  FD_MLDSA512_INTT_L5( r4,  r5,  2UL ); FD_MLDSA512_INTT_L5( r6,  r7,  3UL );
  FD_MLDSA512_INTT_L5( r8,  r9,  4UL ); FD_MLDSA512_INTT_L5( r10, r11, 5UL );
  FD_MLDSA512_INTT_L5( r12, r13, 6UL ); FD_MLDSA512_INTT_L5( r14, r15, 7UL );
#undef FD_MLDSA512_INTT_L5

  /* Layer 4 (len = 16, m = 15..8) */
  FD_MLDSA512_SGS_SAME( r0,  r1,  wwi_bcast( FD_MLDSA_IZ15 ), wwi_bcast( FD_MLDSA_IZS15 ), vq );
  FD_MLDSA512_SGS_SAME( r2,  r3,  wwi_bcast( FD_MLDSA_IZ14 ), wwi_bcast( FD_MLDSA_IZS14 ), vq );
  FD_MLDSA512_SGS_SAME( r4,  r5,  wwi_bcast( FD_MLDSA_IZ13 ), wwi_bcast( FD_MLDSA_IZS13 ), vq );
  FD_MLDSA512_SGS_SAME( r6,  r7,  wwi_bcast( FD_MLDSA_IZ12 ), wwi_bcast( FD_MLDSA_IZS12 ), vq );
  FD_MLDSA512_SGS_SAME( r8,  r9,  wwi_bcast( FD_MLDSA_IZ11 ), wwi_bcast( FD_MLDSA_IZS11 ), vq );
  FD_MLDSA512_SGS_SAME( r10, r11, wwi_bcast( FD_MLDSA_IZ10 ), wwi_bcast( FD_MLDSA_IZS10 ), vq );
  FD_MLDSA512_SGS_SAME( r12, r13, wwi_bcast( FD_MLDSA_IZ9  ), wwi_bcast( FD_MLDSA_IZS9  ), vq );
  FD_MLDSA512_SGS_SAME( r14, r15, wwi_bcast( FD_MLDSA_IZ8  ), wwi_bcast( FD_MLDSA_IZS8  ), vq );

  /* Layer 3 (len = 32, m = 7..4) + reduce32 ONLY on r0, r4, r8, r12 */
  {
    wwi_t z7 = wwi_bcast( FD_MLDSA_IZ7 ), zs7 = wwi_bcast( FD_MLDSA_IZS7 );
    wwi_t z6 = wwi_bcast( FD_MLDSA_IZ6 ), zs6 = wwi_bcast( FD_MLDSA_IZS6 );
    wwi_t z5 = wwi_bcast( FD_MLDSA_IZ5 ), zs5 = wwi_bcast( FD_MLDSA_IZS5 );
    wwi_t z4 = wwi_bcast( FD_MLDSA_IZ4 ), zs4 = wwi_bcast( FD_MLDSA_IZS4 );
    FD_MLDSA512_SGS_SAME( r0,  r2,  z7, zs7, vq ); FD_MLDSA512_SGS_SAME( r1,  r3,  z7, zs7, vq );
    FD_MLDSA512_SGS_SAME( r4,  r6,  z6, zs6, vq ); FD_MLDSA512_SGS_SAME( r5,  r7,  z6, zs6, vq );
    FD_MLDSA512_SGS_SAME( r8,  r10, z5, zs5, vq ); FD_MLDSA512_SGS_SAME( r9,  r11, z5, zs5, vq );
    FD_MLDSA512_SGS_SAME( r12, r14, z4, zs4, vq ); FD_MLDSA512_SGS_SAME( r13, r15, z4, zs4, vq );
    r0  = fd_mldsa512_reduce32( r0,  vq );
    r4  = fd_mldsa512_reduce32( r4,  vq );
    r8  = fd_mldsa512_reduce32( r8,  vq );
    r12 = fd_mldsa512_reduce32( r12, vq );
  }

  /* Layer 2 (len = 64, m = 3, 2) */
  {
    wwi_t z3 = wwi_bcast( FD_MLDSA_IZ3 ), zs3 = wwi_bcast( FD_MLDSA_IZS3 );
    wwi_t z2 = wwi_bcast( FD_MLDSA_IZ2 ), zs2 = wwi_bcast( FD_MLDSA_IZS2 );
    FD_MLDSA512_SGS_SAME( r0,  r4,  z3, zs3, vq ); FD_MLDSA512_SGS_SAME( r1,  r5,  z3, zs3, vq );
    FD_MLDSA512_SGS_SAME( r2,  r6,  z3, zs3, vq ); FD_MLDSA512_SGS_SAME( r3,  r7,  z3, zs3, vq );
    FD_MLDSA512_SGS_SAME( r8,  r12, z2, zs2, vq ); FD_MLDSA512_SGS_SAME( r9,  r13, z2, zs2, vq );
    FD_MLDSA512_SGS_SAME( r10, r14, z2, zs2, vq ); FD_MLDSA512_SGS_SAME( r11, r15, z2, zs2, vq );
  }

  /* Layer 1 (len = 128, m = 1) fused with 256^-1 * R scaling */
  {
    wwi_t vf   = wwi_bcast( FD_MLDSA_FINV_M        );
    wwi_t vfs  = wwi_bcast( FD_MLDSA_FINV_M_SH     );
    wwi_t vfz  = wwi_bcast( FD_MLDSA_IZ1_FINV_M    );
    wwi_t vfzs = wwi_bcast( FD_MLDSA_IZ1_FINV_M_SH );
#define FD_MLDSA512_INTT_L1( ra, rb, k ) do {                                           \
    wwi_t _u = wwi_add( (ra), (rb) );                                                   \
    wwi_t _d = wwi_sub( (ra), (rb) );                                                   \
    wwi_st( p->coeff + 16UL*(k),         fd_mldsa512_shoup_mul_same( _u, vf,  vfs,  vq ) ); \
    wwi_st( p->coeff + 16UL*((k) + 8UL), fd_mldsa512_shoup_mul_same( _d, vfz, vfzs, vq ) ); \
  } while(0)
    FD_MLDSA512_INTT_L1( r0, r8,  0UL ); FD_MLDSA512_INTT_L1( r1, r9,  1UL );
    FD_MLDSA512_INTT_L1( r2, r10, 2UL ); FD_MLDSA512_INTT_L1( r3, r11, 3UL );
    FD_MLDSA512_INTT_L1( r4, r12, 4UL ); FD_MLDSA512_INTT_L1( r5, r13, 5UL );
    FD_MLDSA512_INTT_L1( r6, r14, 6UL ); FD_MLDSA512_INTT_L1( r7, r15, 7UL );
#undef FD_MLDSA512_INTT_L1
  }
}

/* Precompute c_invR[i] = c_hat[i] * R^-1 mod q in [-q/2, q/2] and its
   Shoup multiplier c_sh[i] = round(c_invR[i] * 2^32 / q) (c_sh_od holds
   c_sh >> 32 for odd lanes). Valid for all |c_hat[i]| < 2^31.
   float64 (53-bit significand) is bit-exact for all |r| <= q/2. */

static inline void
fd_mldsa512_shoup_prep_invr( fd_mldsa_poly_t *       c_invr,
                             fd_mldsa_poly_t *       c_sh,
                             fd_mldsa_poly_t *       c_sh_od,
                             fd_mldsa_poly_t const * c_hat ) {
  wwi_t const vq    = wwi_bcast( FD_MLDSA_Q    );
  wwi_t const vqinv = wwi_bcast( FD_MLDSA_QINV );
  wwi_t const v1    = wwi_one();
  __m512d const vsc = _mm512_set1_pd( 4294967296.0 / (double)FD_MLDSA_Q );

  for( ulong k=0UL; k<16UL; k++ ) {
    wwi_t cv  = wwi_ld( c_hat->coeff + 16UL*k );
    wwl_t clo = wwl_mul_ll( cv, v1 );
    wwl_t chi = wwl_mul_ll( wwv_shr( cv, 32 ), v1 );
    wwl_t mlo = wwl_mul_ll( clo, vqinv );
    wwl_t mhi = wwl_mul_ll( chi, vqinv );
    wwl_t rlo = wwl_sub( clo, wwl_mul_ll( mlo, vq ) );
    wwl_t rhi = wwl_sub( chi, wwl_mul_ll( mhi, vq ) );
    wwi_t r   = fd_mldsa512_merge_hi32( rlo, rhi );
    wwi_st( c_invr->coeff + 16UL*k, r );

    __m256i r_lo8  = _mm512_castsi512_si256( r );
    __m256i r_hi8  = _mm512_extracti32x8_epi32( r, 1 );
    __m256i sh_lo8 = _mm512_cvtpd_epi32( _mm512_mul_pd( _mm512_cvtepi32_pd( r_lo8 ), vsc ) );
    __m256i sh_hi8 = _mm512_cvtpd_epi32( _mm512_mul_pd( _mm512_cvtepi32_pd( r_hi8 ), vsc ) );
    wwi_t   sh     = _mm512_inserti32x8( _mm512_castsi256_si512( sh_lo8 ), sh_hi8, 1 );
    wwi_st( c_sh->coeff    + 16UL*k, sh );
    wwi_st( c_sh_od->coeff + 16UL*k, wwv_shr( sh, 32 ) );
  }
}

/* Fused Verify row multiply: r[i] = (sum_{j=0..3} a[j][i]*z[j][i])*R^-1 - t1[i]*c_invr[i] mod q
   in ONE loop (eliminates 32 ZMM loads + 32 ZMM stores vs separate acc_l4 + mul_shoup + sub). */

static inline void
fd_mldsa512_pointwise_acc_l4_sub_shoup( fd_mldsa_poly_t *       r,
                                        fd_mldsa_poly_t const   a[ FD_MLDSA44_L ],
                                        fd_mldsa_poly_t const   z[ FD_MLDSA44_L ],
                                        fd_mldsa_poly_t const * t1,
                                        fd_mldsa_poly_t const * c_invr,
                                        fd_mldsa_poly_t const * c_sh,
                                        fd_mldsa_poly_t const * c_sh_od ) {
  wwi_t const vq    = wwi_bcast( FD_MLDSA_Q    );
  wwi_t const vqinv = wwi_bcast( FD_MLDSA_QINV );
  for( ulong k=0UL; k<16UL; k++ ) {
    wwi_t a0 = wwi_ld( a[ 0 ].coeff + 16UL*k ); wwi_t z0 = wwi_ld( z[ 0 ].coeff + 16UL*k );
    wwi_t a1 = wwi_ld( a[ 1 ].coeff + 16UL*k ); wwi_t z1 = wwi_ld( z[ 1 ].coeff + 16UL*k );
    wwi_t a2 = wwi_ld( a[ 2 ].coeff + 16UL*k ); wwi_t z2 = wwi_ld( z[ 2 ].coeff + 16UL*k );
    wwi_t a3 = wwi_ld( a[ 3 ].coeff + 16UL*k ); wwi_t z3 = wwi_ld( z[ 3 ].coeff + 16UL*k );

    wwl_t plo = wwl_add( wwl_add( wwl_mul_ll( a0, z0 ), wwl_mul_ll( a1, z1 ) ),
                         wwl_add( wwl_mul_ll( a2, z2 ), wwl_mul_ll( a3, z3 ) ) );
    wwl_t phi = wwl_add( wwl_add( wwl_mul_ll( wwv_shr( a0, 32 ), wwv_shr( z0, 32 ) ),
                                  wwl_mul_ll( wwv_shr( a1, 32 ), wwv_shr( z1, 32 ) ) ),
                         wwl_add( wwl_mul_ll( wwv_shr( a2, 32 ), wwv_shr( z2, 32 ) ),
                                  wwl_mul_ll( wwv_shr( a3, 32 ), wwv_shr( z3, 32 ) ) ) );

    wwl_t tlo = wwl_mul_ll( plo, vqinv );
    wwl_t thi = wwl_mul_ll( phi, vqinv );
    wwl_t rlo = wwl_sub( plo, wwl_mul_ll( tlo, vq ) );
    wwl_t rhi = wwl_sub( phi, wwl_mul_ll( thi, vq ) );
    wwi_t az  = fd_mldsa512_merge_hi32( rlo, rhi );

    wwi_t tv  = wwi_ld( t1->coeff      + 16UL*k );
    wwi_t cv  = wwi_ld( c_invr->coeff  + 16UL*k );
    wwi_t sev = wwi_ld( c_sh->coeff    + 16UL*k );
    wwi_t sod = wwi_ld( c_sh_od->coeff + 16UL*k );
    wwl_t pev = wwl_mul_ll( tv, sev );
    wwl_t pod = wwl_mul_ll( wwv_shr( tv, 32 ), sod );
    wwi_t qh  = fd_mldsa512_merge_hi32( pev, pod );
    wwi_t ct1 = wwi_sub( wwi_mul( tv, cv ), wwi_mul( qh, vq ) );

    wwi_st( r->coeff + 16UL*k, wwi_sub( az, ct1 ) );
  }
}

/* Pointwise 4-way Montgomery multiply-accumulate (1 reduction for 4 products). */

static inline void
fd_mldsa512_pointwise_acc_l4( fd_mldsa_poly_t *     r,
                              fd_mldsa_poly_t const a[ FD_MLDSA44_L ],
                              fd_mldsa_poly_t const b[ FD_MLDSA44_L ] ) {
  wwi_t const vq    = wwi_bcast( FD_MLDSA_Q    );
  wwi_t const vqinv = wwi_bcast( FD_MLDSA_QINV );
  for( ulong k=0UL; k<16UL; k++ ) {
    wwi_t a0 = wwi_ld( a[ 0 ].coeff + 16UL*k ); wwi_t b0 = wwi_ld( b[ 0 ].coeff + 16UL*k );
    wwi_t a1 = wwi_ld( a[ 1 ].coeff + 16UL*k ); wwi_t b1 = wwi_ld( b[ 1 ].coeff + 16UL*k );
    wwi_t a2 = wwi_ld( a[ 2 ].coeff + 16UL*k ); wwi_t b2 = wwi_ld( b[ 2 ].coeff + 16UL*k );
    wwi_t a3 = wwi_ld( a[ 3 ].coeff + 16UL*k ); wwi_t b3 = wwi_ld( b[ 3 ].coeff + 16UL*k );

    wwl_t plo = wwl_add( wwl_add( wwl_mul_ll( a0, b0 ), wwl_mul_ll( a1, b1 ) ),
                         wwl_add( wwl_mul_ll( a2, b2 ), wwl_mul_ll( a3, b3 ) ) );
    wwl_t phi = wwl_add( wwl_add( wwl_mul_ll( wwv_shr( a0, 32 ), wwv_shr( b0, 32 ) ),
                                  wwl_mul_ll( wwv_shr( a1, 32 ), wwv_shr( b1, 32 ) ) ),
                         wwl_add( wwl_mul_ll( wwv_shr( a2, 32 ), wwv_shr( b2, 32 ) ),
                                  wwl_mul_ll( wwv_shr( a3, 32 ), wwv_shr( b3, 32 ) ) ) );

    wwl_t tlo = wwl_mul_ll( plo, vqinv );
    wwl_t thi = wwl_mul_ll( phi, vqinv );
    wwl_t rlo = wwl_sub( plo, wwl_mul_ll( tlo, vq ) );
    wwl_t rhi = wwl_sub( phi, wwl_mul_ll( thi, vq ) );
    wwi_st( r->coeff + 16UL*k, fd_mldsa512_merge_hi32( rlo, rhi ) );
  }
}

/* Vectorized polynomial helpers */

static inline void
fd_mldsa512_poly_add( fd_mldsa_poly_t *       r,
                      fd_mldsa_poly_t const * a,
                      fd_mldsa_poly_t const * b ) {
  for( ulong k=0UL; k<16UL; k++ ) {
    wwi_st( r->coeff + 16UL*k, wwi_add( wwi_ld( a->coeff + 16UL*k ), wwi_ld( b->coeff + 16UL*k ) ) );
  }
}

static inline void
fd_mldsa512_poly_sub( fd_mldsa_poly_t *       r,
                      fd_mldsa_poly_t const * a,
                      fd_mldsa_poly_t const * b ) {
  for( ulong k=0UL; k<16UL; k++ ) {
    wwi_st( r->coeff + 16UL*k, wwi_sub( wwi_ld( a->coeff + 16UL*k ), wwi_ld( b->coeff + 16UL*k ) ) );
  }
}

static inline void
fd_mldsa512_poly_caddsubq( fd_mldsa_poly_t * p ) {
  wwi_t const vq = wwi_bcast( FD_MLDSA_Q );
  for( ulong k=0UL; k<16UL; k++ ) {
    wwi_st( p->coeff + 16UL*k, fd_mldsa512_caddsubq( wwi_ld( p->coeff + 16UL*k ), vq ) );
  }
}

static inline void
fd_mldsa512_poly_power2round( fd_mldsa_poly_t *       t1,
                              fd_mldsa_poly_t *       t0,
                              fd_mldsa_poly_t const * t ) {
  wwi_t const v4095 = wwi_bcast( 4095 );
  for( ulong k=0UL; k<16UL; k++ ) {
    wwi_t r  = wwi_ld( t->coeff + 16UL*k );
    wwi_t r1 = wwi_shr( wwi_add( r, v4095 ), 13 );
    wwi_t r0 = wwi_sub( r, wwi_shl( r1, 13 ) );
    wwi_st( t1->coeff + 16UL*k, r1 );
    wwi_st( t0->coeff + 16UL*k, r0 );
  }
}

/* Fast YMM/XMM pack of 16 6-bit w1 values (in [0, 43]) into 12 bytes
   using 1-uop YMM vpmovdw + vpmaddwd + vpermb + XMM 3-dword masked store. */

static inline void
fd_mldsa512_pack16_w1( uchar * out12,
                       wwi_t   r1 ) {
  __m256i const mul64  = _mm256_set1_epi32( 0x00400001 );
  __m256i const pck12y = _mm256_setr_epi8(
    0, 1, 2,  8, 9,10, 16,17,18, 24,25,26, 0,0,0,0,
    0, 0, 0,  0, 0, 0,  0, 0, 0,  0, 0, 0, 0,0,0,0 );
  __m256i r16 = _mm512_cvtepi32_epi16( r1 );
  __m256i p12 = _mm256_madd_epi16( r16, mul64 );
  __m256i p24 = _mm256_or_si256( p12, _mm256_slli_epi64( _mm256_srli_epi64( p12, 32 ), 12 ) );
  __m256i pk  = _mm256_permutexvar_epi8( pck12y, p24 );
  _mm_mask_storeu_epi32( out12, 0x7U, _mm256_castsi256_si128( pk ) );
}

/* Fused caddsubq + Decompose + w1_pack + branchless w0 danger-mask for Sign:
   stores w1_out (192B), w0 (1024B), w1_nz (32B), and w0_dmask (32B, 1 bit per
   coeff where |r0| >= gamma2 - 2*beta = 95,076 — ZERO branches in the loop!). */

static inline void
fd_mldsa512_poly_decompose_pack_danger( uchar * restrict                   w1_out,
                                        ushort * restrict                  w1_nz,
                                        ushort * restrict                  w0_dmask,
                                        fd_mldsa_poly_t * restrict         w0,
                                        fd_mldsa_poly_t const * restrict   w ) {
  wwi_t const v127   = wwi_bcast( 127 );
  wwi_t const v11275 = wwi_bcast( 11275 );
  wwi_t const v2_23  = wwi_bcast( 1 << 23 );
  wwi_t const v43    = wwi_bcast( 43 );
  wwi_t const valpha = wwi_bcast( 2 * FD_MLDSA44_GAMMA2 );
  wwi_t const vhalf  = wwi_bcast( (FD_MLDSA_Q - 1) / 2 );
  wwi_t const vq     = wwi_bcast( FD_MLDSA_Q );
  wwi_t const vdb    = wwi_bcast( FD_MLDSA44_GAMMA2 - 2 * FD_MLDSA44_BETA );
  wwi_t const v0     = wwi_zero();

  for( ulong k=0UL; k<16UL; k++ ) {
    wwi_t r  = fd_mldsa512_caddsubq( wwi_ld( w->coeff + 16UL*k ), vq );
    wwi_t r1 = wwi_shr( wwi_add( r, v127 ), 7 );
    r1 = wwi_shr( wwi_add( wwi_mul( r1, v11275 ), v2_23 ), 24 );
    r1 = wwi_if( wwi_gt( r1, v43 ), v0, r1 );
    wwi_t r0 = wwi_sub( r, wwi_mul( r1, valpha ) );
    r0 = wwi_sub_if( wwi_gt( r0, vhalf ), r0, vq, r0 );
    wwi_st( w0->coeff + 16UL*k, r0 );
    w1_nz   [ k ] = (ushort)wwi_ne( r1, v0 );
    w0_dmask[ k ] = (ushort)wwi_ge( wwi_abs( r0 ), vdb );
    fd_mldsa512_pack16_w1( w1_out + 12UL*k, r1 );
  }
}

/* Compact 128-byte HintBitUnpack (FIPS 204 Algorithm 21) into bitmasks
   h_mask[4][4] (4 ulongs = 256 bits per poly), avoiding a 4 KB zeroed
   int array. */

static inline int
fd_mldsa512_hint_unpack_mask( ulong       h_mask[ FD_MLDSA44_K ][ 4 ],
                              uchar const in    [ FD_MLDSA44_HINT_PACKED_SZ ] ) {
  fd_memset( h_mask, 0, FD_MLDSA44_K * 4UL * sizeof(ulong) );
  ulong idx = 0UL;
  for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
    ulong end = (ulong)in[ FD_MLDSA44_OMEGA + i ];
    if( FD_UNLIKELY( end < idx || end > FD_MLDSA44_OMEGA ) ) return -1;
    ulong first = idx;
    while( idx < end ) {
      if( FD_UNLIKELY( idx > first && in[ idx ] <= in[ idx - 1UL ] ) ) return -1;
      ulong pos = (ulong)in[ idx ];
      h_mask[ i ][ pos >> 6 ] |= 1UL << (pos & 63UL);
      idx++;
    }
  }
  for( ulong j=idx; j<FD_MLDSA44_OMEGA; j++ ) {
    if( FD_UNLIKELY( in[ j ] != 0 ) ) return -1;
  }
  return 0;
}

/* Fused caddsubq + UseHint(h_mask) + polyw1_pack for Verify: writes
   192 packed w1' bytes directly with zero intermediate polynomial. */

static inline void
fd_mldsa512_poly_use_hint_pack( uchar * restrict                   w1_out,
                                fd_mldsa_poly_t const * restrict   w,
                                ulong const * restrict             h_mask ) {
  wwi_t const v127   = wwi_bcast( 127 );
  wwi_t const v11275 = wwi_bcast( 11275 );
  wwi_t const v2_23  = wwi_bcast( 1 << 23 );
  wwi_t const v43    = wwi_bcast( 43 );
  wwi_t const valpha = wwi_bcast( 2 * FD_MLDSA44_GAMMA2 );
  wwi_t const vhalf  = wwi_bcast( (FD_MLDSA_Q - 1) / 2 );
  wwi_t const vq     = wwi_bcast( FD_MLDSA_Q );
  wwi_t const v0     = wwi_zero();
  wwi_t const v1     = wwi_one();

  for( ulong k=0UL; k<16UL; k++ ) {
    wwi_t r  = fd_mldsa512_caddsubq( wwi_ld( w->coeff + 16UL*k ), vq );
    wwi_t r1 = wwi_shr( wwi_add( r, v127 ), 7 );
    r1 = wwi_shr( wwi_add( wwi_mul( r1, v11275 ), v2_23 ), 24 );
    r1 = wwi_if( wwi_gt( r1, v43 ), v0, r1 );
    wwi_t r0 = wwi_sub( r, wwi_mul( r1, valpha ) );
    r0 = wwi_sub_if( wwi_gt( r0, vhalf ), r0, vq, r0 );

    int hm = (int)((h_mask[ k >> 2 ] >> (16UL * (k & 3UL))) & 0xFFFFUL);
    if( hm ) {
      wwi_t r1_inc = wwi_if( wwi_eq( r1, v43 ), v0,  wwi_add( r1, v1 ) );
      wwi_t r1_dec = wwi_if( wwi_eq( r1, v0  ), v43, wwi_sub( r1, v1 ) );
      r1 = wwi_if( hm, wwi_if( wwi_gt( r0, v0 ), r1_inc, r1_dec ), r1 );
    }
    fd_mldsa512_pack16_w1( w1_out + 12UL*k, r1 );
  }
}

/* Fast-path RejNTTPoly directly into permuted NTT order!
   Each pair b=0..7 decodes 32 coefficients from 96 bytes of buf[0..767].
   With probability (q/2^23)^32 = 96.9% per pair (77.9% for the full
   polynomial), all 32 values are < q and are permuted+stored directly
   into out->coeff with ZERO vpcompressd, ZERO popcnt, and ZERO temp copy.
   Returns number of completed pairs (8 == done!). */

static inline ulong
fd_mldsa512_rej_ntt_perm_fast( fd_mldsa_poly_t * out,
                               uchar const *     buf ) {
  wwb_t const idx48 = wwb(
     0, 1, 2, 0,  3, 4, 5, 0,  6, 7, 8, 0,  9,10,11, 0,
    12,13,14, 0, 15,16,17, 0, 18,19,20, 0, 21,22,23, 0,
    24,25,26, 0, 27,28,29, 0, 30,31,32, 0, 33,34,35, 0,
    36,37,38, 0, 39,40,41, 0, 42,43,44, 0, 45,46,47, 0 );
  wwi_t const perm0   = wwi(  0,  4,  2,  6, 16, 20, 18, 22,  8, 12, 10, 14, 24, 28, 26, 30 );
  wwi_t const perm1   = wwi(  1,  5,  3,  7, 17, 21, 19, 23,  9, 13, 11, 15, 25, 29, 27, 31 );
  wwu_t const vmask23 = wwu_bcast( 0x7FFFFFU );
  wwu_t const vq      = wwu_bcast( (uint)FD_MLDSA_Q );

  for( ulong b=0UL; b<8UL; b++ ) {
    wwb_t raw0 = wwb_ldu_ifz( 0x0000FFFFFFFFFFFFUL, buf + 96UL*b        );
    wwb_t raw1 = wwb_ldu_ifz( 0x0000FFFFFFFFFFFFUL, buf + 96UL*b + 48UL );
    wwu_t ra   = wwu_and( wwb_permute_ifz( 0x7777777777777777UL, idx48, raw0 ), vmask23 );
    wwu_t rb   = wwu_and( wwb_permute_ifz( 0x7777777777777777UL, idx48, raw1 ), vmask23 );
    if( FD_UNLIKELY( ((uint)wwu_ge( ra, vq ) | (uint)wwu_ge( rb, vq )) & 0xFFFFU ) ) return b;
    wwi_st( out->coeff + 32UL*b,        wwi_select( perm0, ra, rb ) );
    wwi_st( out->coeff + 32UL*b + 16UL, wwi_select( perm1, ra, rb ) );
  }
  return 8UL;
}

/* Permute pairs [b_start..8) from src[0..(8-b_start)*32) into out->coeff[32*b_start..256). */

static inline void
fd_mldsa512_perm_store_tail( fd_mldsa_poly_t * r,
                             int const *       src,
                             ulong             b_start ) {
  wwi_t const perm0 = wwi(  0,  4,  2,  6, 16, 20, 18, 22,  8, 12, 10, 14, 24, 28, 26, 30 );
  wwi_t const perm1 = wwi(  1,  5,  3,  7, 17, 21, 19, 23,  9, 13, 11, 15, 25, 29, 27, 31 );
  for( ulong b=b_start; b<8UL; b++ ) {
    wwi_t ra = wwi_ld( src + 32UL*(b - b_start)        );
    wwi_t rb = wwi_ld( src + 32UL*(b - b_start) + 16UL );
    wwi_st( r->coeff + 32UL*b,        wwi_select( perm0, ra, rb ) );
    wwi_st( r->coeff + 32UL*b + 16UL, wwi_select( perm1, ra, rb ) );
  }
}

/* Vectorized RejNTTPoly rejection sampler fallback (vpcompressd). */

static inline ulong
fd_mldsa512_rej_ntt_buf( int *         out,
                         ulong         ctr,
                         ulong         target,
                         uchar const * buf,
                         ulong         len ) {
  wwb_t const idx48 = wwb(
     0, 1, 2, 0,  3, 4, 5, 0,  6, 7, 8, 0,  9,10,11, 0,
    12,13,14, 0, 15,16,17, 0, 18,19,20, 0, 21,22,23, 0,
    24,25,26, 0, 27,28,29, 0, 30,31,32, 0, 33,34,35, 0,
    36,37,38, 0, 39,40,41, 0, 42,43,44, 0, 45,46,47, 0 );
  wwu_t const vmask23 = wwu_bcast( 0x7FFFFFU );
  wwu_t const vq      = wwu_bcast( (uint)FD_MLDSA_Q );

  ulong off = 0UL;
  while( off + 48UL <= len && ctr < target ) {
    wwb_t raw  = wwb_ldu_ifz( 0x0000FFFFFFFFFFFFUL, buf + off );
    wwu_t vals = wwu_and( wwb_permute_ifz( 0x7777777777777777UL, idx48, raw ), vmask23 );
    uint  m    = (uint)wwu_lt( vals, vq ) & 0xFFFFU;
    if( FD_LIKELY( m == 0xFFFFU ) ) {
      wwi_stu( out + ctr, vals );
      ctr += 16UL;
    } else {
      wwi_stu( out + ctr, wwu_compress( (int)m, vals ) );
      ctr += (ulong)fd_uint_popcnt( m );
    }
    off += 48UL;
  }
  if( off + 24UL <= len && ctr < target ) {
    wwb_t raw  = wwb_ldu_ifz( 0x00FFFFFFUL, buf + off );
    wwu_t vals = wwu_and( wwb_permute_ifz( 0x7777777777777777UL, idx48, raw ), vmask23 );
    uint  m    = (uint)wwu_lt( vals, vq ) & 0xFFU;
    wwi_stu( out + ctr, wwu_compress( (int)m, vals ) );
    ctr += (ulong)fd_uint_popcnt( m );
  }
  return ctr > target ? target : ctr;
}

/* Vectorized RejBoundedPoly rejection sampler for eta = 2. */

static inline ulong FD_FN_SENSITIVE
fd_mldsa512_rej_bounded_eta2_buf( int *         out,
                                  ulong         ctr,
                                  uchar const * buf,
                                  ulong         len ) {
  wwb_t const idx8 = wwb(
    0,0,0,0, 0,0,0,0, 1,0,0,0, 1,0,0,0,
    2,0,0,0, 2,0,0,0, 3,0,0,0, 3,0,0,0,
    4,0,0,0, 4,0,0,0, 5,0,0,0, 5,0,0,0,
    6,0,0,0, 6,0,0,0, 7,0,0,0, 7,0,0,0 );
  wwi_t const v0f = wwi_bcast( 0x0F );
  wwi_t const v15 = wwi_bcast( 15 );
  wwi_t const lut = wwi( 2, 1, 0, -1, -2,  2, 1, 0, -1, -2,  2, 1, 0, -1, -2,  0 );

  ulong off = 0UL;
  while( off + 8UL <= len && ctr < 256UL ) {
    wwb_t raw  = wwb_ldu_ifz( 0xFFUL, buf + off );
    wwi_t dup  = wwb_permute_ifz( 0x1111111111111111UL, idx8, raw );
    wwi_t nib  = wwi_if( 0xAAAA, wwi_shru( dup, 4 ), wwi_and( dup, v0f ) );
    uint  m    = (uint)wwi_lt( nib, v15 ) & 0xFFFFU;
    wwi_t vals = wwi_permute( nib, lut );
    wwi_stu( out + ctr, wwi_compress( (int)m, vals ) );
    ctr += (ulong)fd_uint_popcnt( m );
    off += 8UL;
  }
  return ctr > 256UL ? 256UL : ctr;
}

/* Vectorized unpacking & packing helpers */

/* Unpack z + chknorm + zero-spill Shoup NTT for Verify. */

static inline uint
fd_mldsa512_polyz_unpack_chknorm_ntt( fd_mldsa_poly_t * r,
                                      uchar const       in[ FD_MLDSA44_POLYZ_PACKED_SZ ],
                                      int               bound ) {
  wwb_t const idx36 = wwb(
     0, 1, 2, 0,  2, 3, 4, 0,  4, 5, 6, 0,  6, 7, 8, 0,
     9,10,11, 0, 11,12,13, 0, 13,14,15, 0, 15,16,17, 0,
    18,19,20, 0, 20,21,22, 0, 22,23,24, 0, 24,25,26, 0,
    27,28,29, 0, 29,30,31, 0, 31,32,33, 0, 33,34,35, 0 );
  wwu_t const vsh     = wwu( 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6 );
  wwu_t const vmask18 = wwu_bcast( 0x3FFFFU );
  wwi_t const vgamma1 = wwi_bcast( FD_MLDSA44_GAMMA1 );
  wwi_t const vb      = wwi_bcast( bound );
  uint bad = 0U;

  for( ulong k=0UL; k<16UL; k++ ) {
    wwb_t raw = wwb_ldu_ifz( 0xFFFFFFFFFUL, in + 36UL*k );
    wwu_t v   = wwb_permute_ifz( 0x7777777777777777UL, idx36, raw );
    wwi_t z   = wwi_sub( vgamma1, wwu_and( wwu_shr_vector( v, vsh ), vmask18 ) );
    bad |= (uint)wwi_ge( wwi_abs( z ), vb );
    wwi_st( r->coeff + 16UL*k, z );
  }
  if( FD_UNLIKELY( bad ) ) return bad;
  fd_mldsa512_ntt( r );
  return 0U;
}

static inline void
fd_mldsa512_polyt1_unpack_shiftl_ntt( fd_mldsa_poly_t * r,
                                      uchar const       in[ FD_MLDSA44_POLYT1_PACKED_SZ ] ) {
  wwb_t const idx20 = wwb(
     0, 1, 0, 0,  1, 2, 0, 0,  2, 3, 0, 0,  3, 4, 0, 0,
     5, 6, 0, 0,  6, 7, 0, 0,  7, 8, 0, 0,  8, 9, 0, 0,
    10,11, 0, 0, 11,12, 0, 0, 12,13, 0, 0, 13,14, 0, 0,
    15,16, 0, 0, 16,17, 0, 0, 17,18, 0, 0, 18,19, 0, 0 );
  wwu_t const vsh     = wwu( 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6 );
  wwu_t const vmask10 = wwu_bcast( 0x3FFU );

  for( ulong k=0UL; k<16UL; k++ ) {
    wwb_t raw = wwb_ldu_ifz( 0xFFFFFUL, in + 20UL*k );
    wwu_t v   = wwb_permute_ifz( 0x3333333333333333UL, idx20, raw );
    wwi_st( r->coeff + 16UL*k, wwi_shl( wwu_and( wwu_shr_vector( v, vsh ), vmask10 ), FD_MLDSA_D ) );
  }
  fd_mldsa512_ntt( r );
}

static inline void
fd_mldsa512_polyz_unpack_and_ntt_danger( fd_mldsa_poly_t * y,
                                         fd_mldsa_poly_t * y_hat,
                                         uchar const       in     [ FD_MLDSA44_POLYZ_PACKED_SZ ],
                                         ushort            y_dmask[ 16 ] ) {
  wwb_t const idx36 = wwb(
     0, 1, 2, 0,  2, 3, 4, 0,  4, 5, 6, 0,  6, 7, 8, 0,
     9,10,11, 0, 11,12,13, 0, 13,14,15, 0, 15,16,17, 0,
    18,19,20, 0, 20,21,22, 0, 22,23,24, 0, 24,25,26, 0,
    27,28,29, 0, 29,30,31, 0, 31,32,33, 0, 33,34,35, 0 );
  wwu_t const vsh     = wwu( 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6 );
  wwu_t const vmask18 = wwu_bcast( 0x3FFFFU );
  wwi_t const vgamma1 = wwi_bcast( FD_MLDSA44_GAMMA1 );
  wwi_t const vdb     = wwi_bcast( FD_MLDSA44_GAMMA1 - 2 * FD_MLDSA44_BETA );

  for( ulong k=0UL; k<16UL; k++ ) {
    wwb_t raw = wwb_ldu_ifz( 0xFFFFFFFFFUL, in + 36UL*k );
    wwu_t v   = wwb_permute_ifz( 0x7777777777777777UL, idx36, raw );
    wwi_t yv  = wwi_sub( vgamma1, wwu_and( wwu_shr_vector( v, vsh ), vmask18 ) );
    wwi_st( y->coeff     + 16UL*k, yv );
    wwi_st( y_hat->coeff + 16UL*k, yv );
    y_dmask[ k ] = (ushort)wwi_ge( wwi_abs( yv ), vdb );
  }
  fd_mldsa512_ntt( y_hat );
}

/* Unpack eta=2 polynomial directly into a 512-byte negacyclic signed-byte
   shift table: tab[0..255] = -s[0..255], tab[256..511] = +s[0..255].
   Every coefficient is in [-2, +2], so any sum of tau=39 signed shifts
   stays in [-78, +78], fitting comfortably in signed int8 with zero overflow. */

static inline void
fd_mldsa512_polyeta_unpack_s8tab( schar       tab[ 512 ],
                                  uchar const in[ FD_MLDSA44_POLYETA_PACKED_SZ ] ) {
  wwb_t const idx6 = wwb(
    0, 1, 0, 0,  0, 1, 0, 0,  0, 1, 0, 0,  1, 2, 0, 0,
    1, 2, 0, 0,  1, 2, 0, 0,  2, 3, 0, 0,  2, 3, 0, 0,
    3, 4, 0, 0,  3, 4, 0, 0,  3, 4, 0, 0,  4, 5, 0, 0,
    4, 5, 0, 0,  4, 5, 0, 0,  5, 6, 0, 0,  5, 6, 0, 0 );
  wwu_t const vsh    = wwu( 0, 3, 6, 1, 4, 7, 2, 5, 0, 3, 6, 1, 4, 7, 2, 5 );
  wwu_t const vmask3 = wwu_bcast( 7U );
  wwi_t const veta   = wwi_bcast( FD_MLDSA44_ETA );
  __m128i const z128 = _mm_setzero_si128();

  for( ulong k=0UL; k<16UL; k++ ) {
    wwb_t raw  = wwb_ldu_ifz( 0x3FUL, in + 6UL*k );
    wwu_t v    = wwb_permute_ifz( 0x3333333333333333UL, idx6, raw );
    wwi_t s32  = wwi_sub( veta, wwu_and( wwu_shr_vector( v, vsh ), vmask3 ) );
    __m128i s8 = _mm512_cvtepi32_epi8( s32 );
    _mm_storeu_si128( (__m128i *)(tab + 256UL + 16UL*k), s8 );
    _mm_storeu_si128( (__m128i *)(tab +         16UL*k), _mm_sub_epi8( z128, s8 ) );
  }
}

/* Unpack t0 polynomial directly into a 512-element negacyclic int16 shift
   table: tab[0..255] = -t0[0..255], tab[256..511] = +t0[0..255].
   Every entry is in [-4096, +4096], so summing <= 7 shifts in int16 stays
   within [-28672, +28672] with zero overflow before widening to int32. */

static inline void
fd_mldsa512_polyt0_unpack_s16tab( short       tab[ 512 ],
                                  uchar const in[ FD_MLDSA44_POLYT0_PACKED_SZ ] ) {
  wwb_t const idx26 = wwb(
     0, 1, 2, 0,  1, 2, 3, 0,  3, 4, 5, 0,  4, 5, 6, 0,
     6, 7, 8, 0,  8, 9,10, 0,  9,10,11, 0, 11,12,13, 0,
    13,14,15, 0, 14,15,16, 0, 16,17,18, 0, 17,18,19, 0,
    19,20,21, 0, 21,22,23, 0, 22,23,24, 0, 24,25,26, 0 );
  wwu_t const vsh     = wwu( 0, 5, 2, 7, 4, 1, 6, 3, 0, 5, 2, 7, 4, 1, 6, 3 );
  wwu_t const vmask13 = wwu_bcast( 0x1FFFU );
  wwi_t const v4096   = wwi_bcast( 4096 );
  __m256i const z256  = _mm256_setzero_si256();

  for( ulong k=0UL; k<16UL; k++ ) {
    wwb_t raw   = wwb_ldu_ifz( 0x3FFFFFFUL, in + 26UL*k );
    wwu_t v     = wwb_permute_ifz( 0x7777777777777777UL, idx26, raw );
    wwi_t t32   = wwi_sub( v4096, wwu_and( wwu_shr_vector( v, vsh ), vmask13 ) );
    __m256i t16 = _mm512_cvtepi32_epi16( t32 );
    _mm256_storeu_si256( (__m256i *)(tab + 256UL + 16UL*k), t16 );
    _mm256_storeu_si256( (__m256i *)(tab +         16UL*k), _mm256_sub_epi16( z256, t16 ) );
  }
}

/* Exact triangle-inequality danger-mask check for r0 = w0 - c*s2 and z = y + c*s1:
   scans 16 ulong words (1,024 bits, zero overflow possible!) and evaluates (c*s)[j]
   ONLY at the ~1.68 (w0) or ~1.22 (y) set bits. Branchless across danger bits. */

static inline int
fd_mldsa512_sparse_dot_s8( schar const * base,
                           uchar const * p_pos,
                           ulong         n_pos,
                           uchar const * p_neg,
                           ulong         n_neg ) {
  int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  ulong t = 0UL;
  for( ; t + 4UL <= n_pos; t += 4UL ) {
    s0 += (int)base[ -(long)p_pos[ t       ] ];
    s1 += (int)base[ -(long)p_pos[ t + 1UL ] ];
    s2 += (int)base[ -(long)p_pos[ t + 2UL ] ];
    s3 += (int)base[ -(long)p_pos[ t + 3UL ] ];
  }
  for( ; t < n_pos; t++ ) s0 += (int)base[ -(long)p_pos[ t ] ];
  t = 0UL;
  for( ; t + 4UL <= n_neg; t += 4UL ) {
    s0 -= (int)base[ -(long)p_neg[ t       ] ];
    s1 -= (int)base[ -(long)p_neg[ t + 1UL ] ];
    s2 -= (int)base[ -(long)p_neg[ t + 2UL ] ];
    s3 -= (int)base[ -(long)p_neg[ t + 3UL ] ];
  }
  for( ; t < n_neg; t++ ) s0 -= (int)base[ -(long)p_neg[ t ] ];
  return (s0 + s1) + (s2 + s3);
}

static inline int
fd_mldsa512_check_danger_r0( fd_mldsa_poly_t const w0      [ FD_MLDSA44_K ],
                             schar const *         s2_tab,
                             ushort const *        w0_dmask,
                             uchar const           p_pos   [ FD_MLDSA44_TAU ],
                             ulong                 n_pos,
                             uchar const           p_neg   [ FD_MLDSA44_TAU ],
                             ulong                 n_neg ) {
  int const bound = FD_MLDSA44_GAMMA2 - FD_MLDSA44_BETA;
  int rej = 0;
  for( ulong pi=0UL; pi<FD_MLDSA44_K; pi++ ) {
    for( ulong g=0UL; g<4UL; g++ ) {
      ulong bits = FD_LOAD( ulong, w0_dmask + 16UL*pi + 4UL*g );
      while( FD_UNLIKELY( bits ) ) {
        ulong j  = 64UL*g + (ulong)fd_ulong_find_lsb( bits );
        int   cs = fd_mldsa512_sparse_dot_s8( s2_tab + 512UL*pi + 256UL + j, p_pos, n_pos, p_neg, n_neg );
        int   r0 = w0[ pi ].coeff[ j ] - cs;
        int   ar = r0 < 0 ? -r0 : r0;
        rej |= (ar >= bound);
        bits &= bits - 1UL;
      }
    }
  }
  return rej;
}

static inline int
fd_mldsa512_check_danger_z( fd_mldsa_poly_t const y      [ FD_MLDSA44_L ],
                            schar const *         s1_tab,
                            ushort const *        y_dmask,
                            uchar const           p_pos  [ FD_MLDSA44_TAU ],
                            ulong                 n_pos,
                            uchar const           p_neg  [ FD_MLDSA44_TAU ],
                            ulong                 n_neg ) {
  int const bound = FD_MLDSA44_GAMMA1 - FD_MLDSA44_BETA;
  int rej = 0;
  for( ulong pi=0UL; pi<FD_MLDSA44_L; pi++ ) {
    for( ulong g=0UL; g<4UL; g++ ) {
      ulong bits = FD_LOAD( ulong, y_dmask + 16UL*pi + 4UL*g );
      while( FD_UNLIKELY( bits ) ) {
        ulong j  = 64UL*g + (ulong)fd_ulong_find_lsb( bits );
        int   cs = fd_mldsa512_sparse_dot_s8( s1_tab + 512UL*pi + 256UL + j, p_pos, n_pos, p_neg, n_neg );
        int   zv = y[ pi ].coeff[ j ] + cs;
        int   az = zv < 0 ? -zv : zv;
        rej |= (az >= bound);
        bits &= bits - 1UL;
      }
    }
  }
  return rej;
}

/* 4-ZMM all-at-once sparse int8 r0 = w0 - c*s2 (runs ONCE on accepted attempt). */

static inline void
fd_mldsa512_sparse_sub_w0_all( fd_mldsa_poly_t * w0,
                               schar const       s2_tab[ 512 ],
                               uchar const       p_pos[ FD_MLDSA44_TAU ],
                               ulong             n_pos,
                               uchar const       p_neg[ FD_MLDSA44_TAU ],
                               ulong             n_neg ) {
  schar const * base = s2_tab + 256UL;
  __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
  for( ulong t=0UL; t<n_pos; t++ ) {
    schar const * p = base - p_pos[ t ];
    a0 = _mm512_add_epi8( a0, _mm512_loadu_si512( p +   0 ) );
    a1 = _mm512_add_epi8( a1, _mm512_loadu_si512( p +  64 ) );
    a2 = _mm512_add_epi8( a2, _mm512_loadu_si512( p + 128 ) );
    a3 = _mm512_add_epi8( a3, _mm512_loadu_si512( p + 192 ) );
  }
  for( ulong t=0UL; t<n_neg; t++ ) {
    schar const * p = base - p_neg[ t ];
    a0 = _mm512_sub_epi8( a0, _mm512_loadu_si512( p +   0 ) );
    a1 = _mm512_sub_epi8( a1, _mm512_loadu_si512( p +  64 ) );
    a2 = _mm512_sub_epi8( a2, _mm512_loadu_si512( p + 128 ) );
    a3 = _mm512_sub_epi8( a3, _mm512_loadu_si512( p + 192 ) );
  }
  __m512i arr[ 4 ] = { a0, a1, a2, a3 };
  for( ulong c=0UL; c<4UL; c++ ) {
    wwi_st( w0->coeff + 64UL*c +  0UL, wwi_sub( wwi_ld( w0->coeff + 64UL*c +  0UL ), _mm512_cvtepi8_epi32( _mm512_castsi512_si128( arr[ c ] ) ) ) );
    wwi_st( w0->coeff + 64UL*c + 16UL, wwi_sub( wwi_ld( w0->coeff + 64UL*c + 16UL ), _mm512_cvtepi8_epi32( _mm512_extracti32x4_epi32( arr[ c ], 1 ) ) ) );
    wwi_st( w0->coeff + 64UL*c + 32UL, wwi_sub( wwi_ld( w0->coeff + 64UL*c + 32UL ), _mm512_cvtepi8_epi32( _mm512_extracti32x4_epi32( arr[ c ], 2 ) ) ) );
    wwi_st( w0->coeff + 64UL*c + 48UL, wwi_sub( wwi_ld( w0->coeff + 64UL*c + 48UL ), _mm512_cvtepi8_epi32( _mm512_extracti32x4_epi32( arr[ c ], 3 ) ) ) );
  }
}

/* 4-ZMM all-at-once sparse int8 z = y + c*s1 (runs ONCE on accepted attempt). */

static inline void
fd_mldsa512_sparse_add_y_all( fd_mldsa_poly_t * y,
                              schar const       s1_tab[ 512 ],
                              uchar const       p_pos[ FD_MLDSA44_TAU ],
                              ulong             n_pos,
                              uchar const       p_neg[ FD_MLDSA44_TAU ],
                              ulong             n_neg ) {
  schar const * base = s1_tab + 256UL;
  __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
  for( ulong t=0UL; t<n_pos; t++ ) {
    schar const * p = base - p_pos[ t ];
    a0 = _mm512_add_epi8( a0, _mm512_loadu_si512( p +   0 ) );
    a1 = _mm512_add_epi8( a1, _mm512_loadu_si512( p +  64 ) );
    a2 = _mm512_add_epi8( a2, _mm512_loadu_si512( p + 128 ) );
    a3 = _mm512_add_epi8( a3, _mm512_loadu_si512( p + 192 ) );
  }
  for( ulong t=0UL; t<n_neg; t++ ) {
    schar const * p = base - p_neg[ t ];
    a0 = _mm512_sub_epi8( a0, _mm512_loadu_si512( p +   0 ) );
    a1 = _mm512_sub_epi8( a1, _mm512_loadu_si512( p +  64 ) );
    a2 = _mm512_sub_epi8( a2, _mm512_loadu_si512( p + 128 ) );
    a3 = _mm512_sub_epi8( a3, _mm512_loadu_si512( p + 192 ) );
  }
  __m512i arr[ 4 ] = { a0, a1, a2, a3 };
  for( ulong c=0UL; c<4UL; c++ ) {
    wwi_st( y->coeff + 64UL*c +  0UL, wwi_add( wwi_ld( y->coeff + 64UL*c +  0UL ), _mm512_cvtepi8_epi32( _mm512_castsi512_si128( arr[ c ] ) ) ) );
    wwi_st( y->coeff + 64UL*c + 16UL, wwi_add( wwi_ld( y->coeff + 64UL*c + 16UL ), _mm512_cvtepi8_epi32( _mm512_extracti32x4_epi32( arr[ c ], 1 ) ) ) );
    wwi_st( y->coeff + 64UL*c + 32UL, wwi_add( wwi_ld( y->coeff + 64UL*c + 32UL ), _mm512_cvtepi8_epi32( _mm512_extracti32x4_epi32( arr[ c ], 2 ) ) ) );
    wwi_st( y->coeff + 64UL*c + 48UL, wwi_add( wwi_ld( y->coeff + 64UL*c + 48UL ), _mm512_cvtepi8_epi32( _mm512_extracti32x4_epi32( arr[ c ], 3 ) ) ) );
  }
}

/* 4-ZMM simultaneous sparse int16-accumulated c * t0 + fused ||ct0|| < gamma2
   + MakeHint + direct hint packing (2 passes of 128 coeffs instead of 8 single-ZMM
   passes -> 4x fewer loop restarts and 4x ILP!). */

static inline uint
fd_mldsa512_sparse_ct0_hint_pack( uchar                   hint_out[ FD_MLDSA44_HINT_PACKED_SZ ],
                                  ulong *                 nhints_io,
                                  short const             t0_tab[ 512 ],
                                  uchar const             p_pos[ FD_MLDSA44_TAU ],
                                  ulong                   n_pos,
                                  uchar const             p_neg[ FD_MLDSA44_TAU ],
                                  ulong                   n_neg,
                                  fd_mldsa_poly_t const * w0,
                                  ushort const            w1_nz[ 16 ] ) {
  wwi_t const vg2  = wwi_bcast(  FD_MLDSA44_GAMMA2 );
  wwi_t const vng2 = wwi_bcast( -FD_MLDSA44_GAMMA2 );
  ulong idx = *nhints_io;

  for( ulong half=0UL; half<2UL; half++ ) {
    short const * base = t0_tab + 256UL + 128UL*half;
    wwi_t c[ 8 ];
    for( ulong j=0UL; j<8UL; j++ ) c[ j ] = wwi_zero();

    for( ulong t=0UL; t<n_pos; ) {
      ulong end = t + 7UL;
      if( end > n_pos ) end = n_pos;
      short const * p = base - p_pos[ t ];
      __m512i a0 = _mm512_loadu_si512( p +  0 );
      __m512i a1 = _mm512_loadu_si512( p + 32 );
      __m512i a2 = _mm512_loadu_si512( p + 64 );
      __m512i a3 = _mm512_loadu_si512( p + 96 );
      for( t++; t<end; t++ ) {
        p  = base - p_pos[ t ];
        a0 = _mm512_add_epi16( a0, _mm512_loadu_si512( p +  0 ) );
        a1 = _mm512_add_epi16( a1, _mm512_loadu_si512( p + 32 ) );
        a2 = _mm512_add_epi16( a2, _mm512_loadu_si512( p + 64 ) );
        a3 = _mm512_add_epi16( a3, _mm512_loadu_si512( p + 96 ) );
      }
      c[ 0 ] = wwi_add( c[ 0 ], _mm512_cvtepi16_epi32( _mm512_castsi512_si256( a0 ) ) );
      c[ 1 ] = wwi_add( c[ 1 ], _mm512_cvtepi16_epi32( _mm512_extracti64x4_epi64( a0, 1 ) ) );
      c[ 2 ] = wwi_add( c[ 2 ], _mm512_cvtepi16_epi32( _mm512_castsi512_si256( a1 ) ) );
      c[ 3 ] = wwi_add( c[ 3 ], _mm512_cvtepi16_epi32( _mm512_extracti64x4_epi64( a1, 1 ) ) );
      c[ 4 ] = wwi_add( c[ 4 ], _mm512_cvtepi16_epi32( _mm512_castsi512_si256( a2 ) ) );
      c[ 5 ] = wwi_add( c[ 5 ], _mm512_cvtepi16_epi32( _mm512_extracti64x4_epi64( a2, 1 ) ) );
      c[ 6 ] = wwi_add( c[ 6 ], _mm512_cvtepi16_epi32( _mm512_castsi512_si256( a3 ) ) );
      c[ 7 ] = wwi_add( c[ 7 ], _mm512_cvtepi16_epi32( _mm512_extracti64x4_epi64( a3, 1 ) ) );
    }

    for( ulong t=0UL; t<n_neg; ) {
      ulong end = t + 7UL;
      if( end > n_neg ) end = n_neg;
      short const * p = base - p_neg[ t ];
      __m512i a0 = _mm512_loadu_si512( p +  0 );
      __m512i a1 = _mm512_loadu_si512( p + 32 );
      __m512i a2 = _mm512_loadu_si512( p + 64 );
      __m512i a3 = _mm512_loadu_si512( p + 96 );
      for( t++; t<end; t++ ) {
        p  = base - p_neg[ t ];
        a0 = _mm512_add_epi16( a0, _mm512_loadu_si512( p +  0 ) );
        a1 = _mm512_add_epi16( a1, _mm512_loadu_si512( p + 32 ) );
        a2 = _mm512_add_epi16( a2, _mm512_loadu_si512( p + 64 ) );
        a3 = _mm512_add_epi16( a3, _mm512_loadu_si512( p + 96 ) );
      }
      c[ 0 ] = wwi_sub( c[ 0 ], _mm512_cvtepi16_epi32( _mm512_castsi512_si256( a0 ) ) );
      c[ 1 ] = wwi_sub( c[ 1 ], _mm512_cvtepi16_epi32( _mm512_extracti64x4_epi64( a0, 1 ) ) );
      c[ 2 ] = wwi_sub( c[ 2 ], _mm512_cvtepi16_epi32( _mm512_castsi512_si256( a1 ) ) );
      c[ 3 ] = wwi_sub( c[ 3 ], _mm512_cvtepi16_epi32( _mm512_extracti64x4_epi64( a1, 1 ) ) );
      c[ 4 ] = wwi_sub( c[ 4 ], _mm512_cvtepi16_epi32( _mm512_castsi512_si256( a2 ) ) );
      c[ 5 ] = wwi_sub( c[ 5 ], _mm512_cvtepi16_epi32( _mm512_extracti64x4_epi64( a2, 1 ) ) );
      c[ 6 ] = wwi_sub( c[ 6 ], _mm512_cvtepi16_epi32( _mm512_castsi512_si256( a3 ) ) );
      c[ 7 ] = wwi_sub( c[ 7 ], _mm512_cvtepi16_epi32( _mm512_extracti64x4_epi64( a3, 1 ) ) );
    }

    for( ulong s=0UL; s<8UL; s++ ) {
      ulong k = 8UL*half + s;
      if( FD_UNLIKELY( wwi_ge( wwi_abs( c[ s ] ), vg2 ) ) ) return 1U;
      wwi_t x = wwi_add( wwi_ld( w0->coeff + 16UL*k ), c[ s ] );
      uint  m = (uint)(wwi_gt( x, vg2 ) | wwi_lt( x, vng2 ) | (wwi_eq( x, vng2 ) & (int)w1_nz[ k ])) & 0xFFFFU;
      ulong p = (ulong)fd_uint_popcnt( m );
      if( FD_UNLIKELY( idx + p > FD_MLDSA44_OMEGA ) ) return 1U;
      while( m ) {
        uint bit = (uint)fd_uint_find_lsb( m );
        hint_out[ idx++ ] = (uchar)(16UL*k + (ulong)bit);
        m &= m - 1U;
      }
    }
  }
  *nhints_io = idx;
  return 0U;
}

static inline void
fd_mldsa512_polyt1_pack( uchar                   out[ FD_MLDSA44_POLYT1_PACKED_SZ ],
                         fd_mldsa_poly_t const * a ) {
  wwv_t const vmask32 = wwv_bcast( 0xFFFFFFFFUL );
  wwb_t const pck20   = wwb(
     0, 1, 2, 3, 4, 16,17,18,19,20, 32,33,34,35,36, 48,
    49,50,51,52, 0,  0, 0, 0, 0, 0,  0, 0, 0, 0, 0,  0,
     0, 0, 0, 0, 0,  0, 0, 0, 0, 0,  0, 0, 0, 0, 0,  0,
     0, 0, 0, 0, 0,  0, 0, 0, 0, 0,  0, 0, 0, 0, 0,  0 );
  for( ulong k=0UL; k<16UL; k++ ) {
    wwi_t v  = wwi_ld( a->coeff + 16UL*k );
    wwi_t ev = wwi_shuffle_even( v, v );
    wwi_t od = wwi_shuffle_odd ( v, v );
    wwi_t p  = wwi_or( ev, wwi_shl( od, 10 ) );
    wwv_t q  = wwv_or( wwv_and( p, vmask32 ), wwv_shl( wwv_shr( p, 32 ), 20 ) );
    wwb_stu_if( 0xFFFFFUL, out + 20UL*k, wwb_permute( pck20, q ) );
  }
}

static inline void FD_FN_SENSITIVE
fd_mldsa512_polyt0_pack( uchar                   out[ FD_MLDSA44_POLYT0_PACKED_SZ ],
                         fd_mldsa_poly_t const * a ) {
  wwi_t const v4096   = wwi_bcast( 4096 );
  wwv_t const vmask32 = wwv_bcast( 0xFFFFFFFFUL );
  wwv_t const p04     = wwv( 0, 4, 0, 0, 0, 0, 0, 0 );
  wwv_t const p15     = wwv( 1, 5, 0, 0, 0, 0, 0, 0 );
  wwv_t const p26     = wwv( 2, 6, 0, 0, 0, 0, 0, 0 );
  wwv_t const p37     = wwv( 3, 7, 0, 0, 0, 0, 0, 0 );
  wwb_t const pck26   = wwb(
     0, 1, 2, 3, 4, 5, 6, 7, 64,65,66,67,68,  8, 9,10,
    11,12,13,14,15,72,73,74, 75,76, 0, 0, 0,  0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0,  0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0,  0, 0, 0 );
  for( ulong k=0UL; k<16UL; k++ ) {
    wwi_t t      = wwi_sub( v4096, wwi_ld( a->coeff + 16UL*k ) );
    wwv_t pair26 = wwv_or( wwv_and( t, vmask32 ), wwv_shl( wwv_shr( t, 32 ), 13 ) );
    wwv_t lo52   = wwv_or( wwv_permute( p04, pair26 ), wwv_shl( wwv_permute( p15, pair26 ), 26 ) );
    wwv_t hi52   = wwv_or( wwv_permute( p26, pair26 ), wwv_shl( wwv_permute( p37, pair26 ), 26 ) );
    wwv_t w_lo   = wwv_or( lo52, wwv_shl( hi52, 52 ) );
    wwv_t w_hi   = wwv_shr( hi52, 12 );
    wwb_stu_if( 0x3FFFFFFUL, out + 26UL*k, wwb_select( pck26, w_lo, w_hi ) );
  }
}

static inline void FD_FN_SENSITIVE
fd_mldsa512_polyeta_pack( uchar                   out[ FD_MLDSA44_POLYETA_PACKED_SZ ],
                          fd_mldsa_poly_t const * a ) {
  wwi_t const veta    = wwi_bcast( FD_MLDSA44_ETA );
  wwv_t const vmask32 = wwv_bcast( 0xFFFFFFFFUL );
  wwv_t const p04     = wwv( 0, 4, 0, 0, 0, 0, 0, 0 );
  wwv_t const p26     = wwv( 2, 6, 0, 0, 0, 0, 0, 0 );
  wwb_t const pck6    = wwb(
     0, 1, 2,  8, 9,10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 );
  for( ulong k=0UL; k<16UL; k++ ) {
    wwi_t t  = wwi_sub( veta, wwi_ld( a->coeff + 16UL*k ) );
    wwi_t ev = wwi_shuffle_even( t, t );
    wwi_t od = wwi_shuffle_odd ( t, t );
    wwi_t p  = wwi_or( ev, wwi_shl( od, 3 ) );
    wwv_t q  = wwv_or( wwv_and( p, vmask32 ), wwv_shl( wwv_shr( p, 32 ), 6 ) );
    wwv_t r  = wwv_or( wwv_permute( p04, q ), wwv_shl( wwv_permute( p26, q ), 12 ) );
    wwb_stu_if( 0x3FUL, out + 6UL*k, wwb_permute( pck6, r ) );
  }
}

static inline void FD_FN_SENSITIVE
fd_mldsa512_polyz_pack( uchar                   out[ FD_MLDSA44_POLYZ_PACKED_SZ ],
                        fd_mldsa_poly_t const * a ) {
  wwi_t const vgamma1 = wwi_bcast( FD_MLDSA44_GAMMA1 );
  wwv_t const vmask32 = wwv_bcast( 0xFFFFFFFFUL );
  wwv_t const peven   = wwv( 0, 2, 4, 6, 0, 0, 0, 0 );
  wwv_t const podd    = wwv( 1, 3, 5, 7, 0, 0, 0, 0 );
  wwb_t const pck36   = wwb(
     0, 1, 2, 3, 4, 5, 6, 7, 64,  8, 9,10,11,12,13,14,
    15,72,16,17,18,19,20,21, 22, 23,80,24,25,26,27,28,
    29,30,31,88, 0, 0, 0, 0,  0,  0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0,  0,  0, 0, 0, 0, 0, 0, 0 );
  for( ulong k=0UL; k<16UL; k++ ) {
    wwi_t t      = wwi_sub( vgamma1, wwi_ld( a->coeff + 16UL*k ) );
    wwv_t pair36 = wwv_or( wwv_and( t, vmask32 ), wwv_shl( wwv_shr( t, 32 ), 18 ) );
    wwv_t lo     = wwv_permute( peven, pair36 );
    wwv_t hi     = wwv_permute( podd,  pair36 );
    wwv_t w_lo   = wwv_or( lo, wwv_shl( hi, 36 ) );
    wwv_t w_hi   = wwv_shr( hi, 28 );
    wwb_stu_if( 0xFFFFFFFFFUL, out + 36UL*k, wwb_select( pck36, w_lo, w_hi ) );
  }
}

#endif /* HEADER_fd_src_ballet_mldsa_avx512_fd_mldsa_poly_h */

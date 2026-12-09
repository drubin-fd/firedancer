#ifndef HEADER_fd_src_ballet_mlkem_avx512_fd_mlkem_poly_h
#define HEADER_fd_src_ballet_mlkem_avx512_fd_mlkem_poly_h

#include "../fd_mlkem_private.h"
#include "fd_mlkem_tables.h"
#include "../../../util/simd/fd_sse.h"
#include "../../../util/simd/fd_avx.h"
#include "../../../util/simd/fd_avx512.h"

/* 64-byte aligned polynomial and mulcache representations for AVX-512.
   All polynomials remain in standard FIPS 203 order (no permuted NTT
   representation needed). */

struct WW_ATTR fd_mlkem_poly512 {
  short coeff[ 256 ];
};
typedef struct fd_mlkem_poly512 fd_mlkem_poly512_t;

struct WW_ATTR fd_mlkem_mulcache512 {
  short ec[ 256 ]; /* [b0*R, b1*gamma_i*R, ...] mod q */
  short sw[ 256 ]; /* [b1*R, b0*R, ...]         mod q */
};
typedef struct fd_mlkem_mulcache512 fd_mlkem_mulcache512_t;

/* 32-wide 16-bit centered Shoup modular multiplication using vpmulhrsw.
   For any int16 input a in [-32768, 32767] and centered twiddle b in
   [-1664, 1664] with b_shoup = round(b * 2^15 / 3329), produces
   r = a*b mod q strictly in [-3311, 3311] in standard domain. */

static inline wws_t
fd_mlkem512_fq_mul( wws_t a,
                    wws_t b,
                    wws_t b_shoup,
                    wws_t vq ) {
  wws_t qh = wws_mulhrs( a,  b_shoup );
  wws_t p  = wws_mullo ( a,  b       );
  wws_t qq = wws_mullo ( qh, vq      );
  return wws_sub( p, qq );
}

/* 32-wide centered Barrett reduction: maps any int16 in [-32768, 32767]
   into [-1664, 1664]. */

static inline wws_t
fd_mlkem512_barrett( wws_t a,
                     wws_t vq ) {
  wws_t const vv   = wws_bcast( FD_MLKEM_BARRETT_V );
  wws_t const v512 = wws_bcast( 512 );
  wws_t t = wws_mulhi( a, vv );
  t = wws_shr( wws_add( t, v512 ), 10 );
  return wws_sub( a, wws_mullo( t, vq ) );
}

/* 32-wide canonical reduction to [0, 3328]. */

static inline wws_t
fd_mlkem512_cmod_q( wws_t a,
                    wws_t vq ) {
  wws_t r = fd_mlkem512_barrett( a, vq );
  return wws_add_if( wws_signmask( r ), r, vq, r );
}

#define FD_MLKEM512_CT_BFLY( u, v, zv, zpv, vq ) do { \
    wws_t _t = fd_mlkem512_fq_mul( (v), (zv), (zpv), (vq) ); \
    (v) = wws_sub( (u), _t ); \
    (u) = wws_add( (u), _t ); \
  } while(0)

#define FD_MLKEM512_GS_BFLY( u, v, zv, zpv, vq ) do { \
    wws_t _d = wws_sub( (v), (u) ); \
    (u) = wws_add( (u), (v) ); \
    (v) = fd_mlkem512_fq_mul( _d, (zv), (zpv), (vq) ); \
  } while(0)

/* 8-ZMM fully in-register 7-layer AVX-512 Forward NTT (FIPS 203 Alg 9).
   Input coefficients in [-3328, 3328]; output coefficients in standard
   FIPS 203 NTT order with |coeff| <= 26505 (no overflow across all 7
   layers, zero intermediate Barrett reductions). */

static inline void
fd_mlkem512_ntt( fd_mlkem_poly512_t * p ) {
  wws_t const vq = wws_bcast( FD_MLKEM_Q );
  wwi_t const unperm0 = wwi(  0, 16,  2, 18,  1, 17,  3, 19,  8, 24, 10, 26,  9, 25, 11, 27 );
  wwi_t const unperm1 = wwi(  4, 20,  6, 22,  5, 21,  7, 23, 12, 28, 14, 30, 13, 29, 15, 31 );

  wws_t r0 = wws_ld( p->coeff +   0 );
  wws_t r1 = wws_ld( p->coeff +  32 );
  wws_t r2 = wws_ld( p->coeff +  64 );
  wws_t r3 = wws_ld( p->coeff +  96 );
  wws_t r4 = wws_ld( p->coeff + 128 );
  wws_t r5 = wws_ld( p->coeff + 160 );
  wws_t r6 = wws_ld( p->coeff + 192 );
  wws_t r7 = wws_ld( p->coeff + 224 );

  /* Layer 1 (len = 128): zero shuffles */
  {
    wws_t zv  = wws_bcast( FD_MLKEM_Z1  );
    wws_t zpv = wws_bcast( FD_MLKEM_ZP1 );
    FD_MLKEM512_CT_BFLY( r0, r4, zv, zpv, vq );
    FD_MLKEM512_CT_BFLY( r1, r5, zv, zpv, vq );
    FD_MLKEM512_CT_BFLY( r2, r6, zv, zpv, vq );
    FD_MLKEM512_CT_BFLY( r3, r7, zv, zpv, vq );
  }

  /* Layer 2 (len = 64): zero shuffles */
  {
    wws_t zv2  = wws_bcast( FD_MLKEM_Z2  );
    wws_t zpv2 = wws_bcast( FD_MLKEM_ZP2 );
    wws_t zv3  = wws_bcast( FD_MLKEM_Z3  );
    wws_t zpv3 = wws_bcast( FD_MLKEM_ZP3 );
    FD_MLKEM512_CT_BFLY( r0, r2, zv2, zpv2, vq );
    FD_MLKEM512_CT_BFLY( r1, r3, zv2, zpv2, vq );
    FD_MLKEM512_CT_BFLY( r4, r6, zv3, zpv3, vq );
    FD_MLKEM512_CT_BFLY( r5, r7, zv3, zpv3, vq );
  }

  /* Layer 3 (len = 32): zero shuffles */
  FD_MLKEM512_CT_BFLY( r0, r1, wws_bcast( FD_MLKEM_Z4 ), wws_bcast( FD_MLKEM_ZP4 ), vq );
  FD_MLKEM512_CT_BFLY( r2, r3, wws_bcast( FD_MLKEM_Z5 ), wws_bcast( FD_MLKEM_ZP5 ), vq );
  FD_MLKEM512_CT_BFLY( r4, r5, wws_bcast( FD_MLKEM_Z6 ), wws_bcast( FD_MLKEM_ZP6 ), vq );
  FD_MLKEM512_CT_BFLY( r6, r7, wws_bcast( FD_MLKEM_Z7 ), wws_bcast( FD_MLKEM_ZP7 ), vq );

  /* Layers 4, 5, 6, 7 (len = 16, 8, 4, 2) + final wwi_select unpermute */
#define FD_MLKEM512_NTT_PAIR( ra, rb, blk ) do { \
    wws_t _a  = wwv_pack_halves( (ra), 0, (rb), 0 ); \
    wws_t _b  = wwv_pack_halves( (ra), 1, (rb), 1 ); \
    FD_MLKEM512_CT_BFLY( _a, _b, wws_ld( fd_mlkem_ntt_z4 [ blk ] ), wws_ld( fd_mlkem_ntt_zp4[ blk ] ), vq ); \
    wws_t _a5 = wwv_shuffle_128( _a, _b, 0x88 ); \
    wws_t _b5 = wwv_shuffle_128( _a, _b, 0xDD ); \
    FD_MLKEM512_CT_BFLY( _a5, _b5, wws_ld( fd_mlkem_ntt_z5 [ blk ] ), wws_ld( fd_mlkem_ntt_zp5[ blk ] ), vq ); \
    wws_t _a6 = wwv_unpacklo( _a5, _b5 ); \
    wws_t _b6 = wwv_unpackhi( _a5, _b5 ); \
    FD_MLKEM512_CT_BFLY( _a6, _b6, wws_ld( fd_mlkem_ntt_z6 [ blk ] ), wws_ld( fd_mlkem_ntt_zp6[ blk ] ), vq ); \
    wws_t _a7 = wwi_shuffle_even( _a6, _b6 ); \
    wws_t _b7 = wwi_shuffle_odd ( _a6, _b6 ); \
    FD_MLKEM512_CT_BFLY( _a7, _b7, wws_ld( fd_mlkem_ntt_z7 [ blk ] ), wws_ld( fd_mlkem_ntt_zp7[ blk ] ), vq ); \
    (ra) = wwi_select( unperm0, _a7, _b7 ); \
    (rb) = wwi_select( unperm1, _a7, _b7 ); \
  } while(0)

  FD_MLKEM512_NTT_PAIR( r0, r1, 0 );
  FD_MLKEM512_NTT_PAIR( r2, r3, 1 );
  FD_MLKEM512_NTT_PAIR( r4, r5, 2 );
  FD_MLKEM512_NTT_PAIR( r6, r7, 3 );

#undef FD_MLKEM512_NTT_PAIR

  wws_st( p->coeff +   0, r0 );
  wws_st( p->coeff +  32, r1 );
  wws_st( p->coeff +  64, r2 );
  wws_st( p->coeff +  96, r3 );
  wws_st( p->coeff + 128, r4 );
  wws_st( p->coeff + 160, r5 );
  wws_st( p->coeff + 192, r6 );
  wws_st( p->coeff + 224, r7 );
}

/* 8-ZMM fully in-register 7-layer AVX-512 Inverse NTT (FIPS 203 Alg 10).
   Input coefficients in (-q, q) in standard FIPS 203 NTT order; output
   coefficients strictly in (-q, q) with 128^-1 fused into Layer 1. */

static inline void
fd_mlkem512_intt( fd_mlkem_poly512_t * p ) {
  wws_t const vq = wws_bcast( FD_MLKEM_Q );
  wwi_t const intt_in0 = wwi(  0,  4,  2,  6, 16, 20, 18, 22,  8, 12, 10, 14, 24, 28, 26, 30 );
  wwi_t const intt_in1 = wwi(  1,  5,  3,  7, 17, 21, 19, 23,  9, 13, 11, 15, 25, 29, 27, 31 );

  wws_t r0 = wws_ld( p->coeff +   0 );
  wws_t r1 = wws_ld( p->coeff +  32 );
  wws_t r2 = wws_ld( p->coeff +  64 );
  wws_t r3 = wws_ld( p->coeff +  96 );
  wws_t r4 = wws_ld( p->coeff + 128 );
  wws_t r5 = wws_ld( p->coeff + 160 );
  wws_t r6 = wws_ld( p->coeff + 192 );
  wws_t r7 = wws_ld( p->coeff + 224 );

  /* Layers 7, 6, 5 (len = 2, 4, 8), single mid-pass Barrett, Layer 4 (len = 16) */
#define FD_MLKEM512_INTT_PAIR( ra, rb, blk ) do { \
    wws_t _a7 = wwi_select( intt_in0, (ra), (rb) ); \
    wws_t _b7 = wwi_select( intt_in1, (ra), (rb) ); \
    FD_MLKEM512_GS_BFLY( _a7, _b7, wws_ld( fd_mlkem_intt_z7 [ blk ] ), wws_ld( fd_mlkem_intt_zp7[ blk ] ), vq ); \
    wws_t _a6 = wwi_unpacklo( _a7, _b7 ); \
    wws_t _b6 = wwi_unpackhi( _a7, _b7 ); \
    FD_MLKEM512_GS_BFLY( _a6, _b6, wws_ld( fd_mlkem_intt_z6 [ blk ] ), wws_ld( fd_mlkem_intt_zp6[ blk ] ), vq ); \
    wws_t _a5 = wwv_unpacklo( _a6, _b6 ); \
    wws_t _b5 = wwv_unpackhi( _a6, _b6 ); \
    FD_MLKEM512_GS_BFLY( _a5, _b5, wws_ld( fd_mlkem_intt_z5 [ blk ] ), wws_ld( fd_mlkem_intt_zp5[ blk ] ), vq ); \
    _a5 = fd_mlkem512_barrett( _a5, vq ); \
    _b5 = fd_mlkem512_barrett( _b5, vq ); \
    wws_t _a4 = wwv_pack_halves( _a5, 0, _b5, 0 ); \
    wws_t _b4 = wwv_pack_halves( _a5, 1, _b5, 1 ); \
    FD_MLKEM512_GS_BFLY( _a4, _b4, wws_ld( fd_mlkem_intt_z4 [ blk ] ), wws_ld( fd_mlkem_intt_zp4[ blk ] ), vq ); \
    (ra) = wwv_shuffle_128( _a4, _b4, 0x88 ); \
    (rb) = wwv_shuffle_128( _a4, _b4, 0xDD ); \
  } while(0)

  FD_MLKEM512_INTT_PAIR( r0, r1, 0 );
  FD_MLKEM512_INTT_PAIR( r2, r3, 1 );
  FD_MLKEM512_INTT_PAIR( r4, r5, 2 );
  FD_MLKEM512_INTT_PAIR( r6, r7, 3 );

#undef FD_MLKEM512_INTT_PAIR

  /* Layer 3 (len = 32): zero shuffles */
  FD_MLKEM512_GS_BFLY( r0, r1, wws_bcast( FD_MLKEM_Z7 ), wws_bcast( FD_MLKEM_ZP7 ), vq );
  FD_MLKEM512_GS_BFLY( r2, r3, wws_bcast( FD_MLKEM_Z6 ), wws_bcast( FD_MLKEM_ZP6 ), vq );
  FD_MLKEM512_GS_BFLY( r4, r5, wws_bcast( FD_MLKEM_Z5 ), wws_bcast( FD_MLKEM_ZP5 ), vq );
  FD_MLKEM512_GS_BFLY( r6, r7, wws_bcast( FD_MLKEM_Z4 ), wws_bcast( FD_MLKEM_ZP4 ), vq );

  /* Layer 2 (len = 64): zero shuffles */
  {
    wws_t zv3  = wws_bcast( FD_MLKEM_Z3  );
    wws_t zpv3 = wws_bcast( FD_MLKEM_ZP3 );
    wws_t zv2  = wws_bcast( FD_MLKEM_Z2  );
    wws_t zpv2 = wws_bcast( FD_MLKEM_ZP2 );
    FD_MLKEM512_GS_BFLY( r0, r2, zv3, zpv3, vq );
    FD_MLKEM512_GS_BFLY( r1, r3, zv3, zpv3, vq );
    FD_MLKEM512_GS_BFLY( r4, r6, zv2, zpv2, vq );
    FD_MLKEM512_GS_BFLY( r5, r7, zv2, zpv2, vq );
  }

  /* Layer 1 (len = 128) with 128^-1 = 3303 (-26) fused into both outputs */
  {
    wws_t zu  = wws_bcast( FD_MLKEM_NINV      );
    wws_t zup = wws_bcast( FD_MLKEM_NINV_P    );
    wws_t zv  = wws_bcast( FD_MLKEM_Z1_NINV   );
    wws_t zvp = wws_bcast( FD_MLKEM_Z1_NINV_P );

#define FD_MLKEM512_INTT_LAST( u, v ) do { \
      wws_t _s = wws_add( (u), (v) ); \
      wws_t _d = wws_sub( (v), (u) ); \
      (u) = fd_mlkem512_fq_mul( _s, zu, zup, vq ); \
      (v) = fd_mlkem512_fq_mul( _d, zv, zvp, vq ); \
    } while(0)

    FD_MLKEM512_INTT_LAST( r0, r4 );
    FD_MLKEM512_INTT_LAST( r1, r5 );
    FD_MLKEM512_INTT_LAST( r2, r6 );
    FD_MLKEM512_INTT_LAST( r3, r7 );

#undef FD_MLKEM512_INTT_LAST
  }

  wws_st( p->coeff +   0, r0 );
  wws_st( p->coeff +  32, r1 );
  wws_st( p->coeff +  64, r2 );
  wws_st( p->coeff +  96, r3 );
  wws_st( p->coeff + 128, r4 );
  wws_st( p->coeff + 160, r5 );
  wws_st( p->coeff + 192, r6 );
  wws_st( p->coeff + 224, r7 );
}

#undef FD_MLKEM512_CT_BFLY
#undef FD_MLKEM512_GS_BFLY

/* Precompute Montgomery-scaled mulcache for vector element b:
     ec = [b0*R, b1*gamma_i*R, ...] mod q   (in (-q, q))
     sw = [b1*R, b0*R, ...]         mod q   (in (-q, q))
   Accepts unreduced NTT output |b| <= 26505 and reduces implicitly. */

static inline void
fd_mlkem512_mulcache_compute( fd_mlkem_mulcache512_t *   cache,
                              fd_mlkem_poly512_t const * b ) {
  wws_t const vq  = wws_bcast( FD_MLKEM_Q       );
  wws_t const vr  = wws_bcast( FD_MLKEM_MONT_R  );
  wws_t const vrp = wws_bcast( FD_MLKEM_MONT_RP );

  for( ulong i=0UL; i<8UL; i++ ) {
    wws_t bv    = wws_ld( b->coeff + 32UL*i );
    wws_t bmont = fd_mlkem512_fq_mul( bv, vr, vrp, vq );
    wws_t bsw   = wwi_rol( bmont, 16 );
    wws_t bec   = fd_mlkem512_fq_mul( bv, wws_ld( fd_mlkem_ec_z[ i ] ), wws_ld( fd_mlkem_ec_zp[ i ] ), vq );
    wws_st( cache->ec + 32UL*i, bec );
    wws_st( cache->sw + 32UL*i, bsw );
  }
}

/* Fused k=3 dot product in NTT domain using wws_madd_wwi + AVX-512VNNI
   wws_madd_acc_wwi with 32-bit accumulation and 32->16 Montgomery
   reduction.  Because b_cache is pre-scaled by R = 2^16 mod q, output
   is directly in standard domain and strictly in (-q, q). */

static inline void
fd_mlkem512_basemul_k3( fd_mlkem_poly512_t *         r,
                        fd_mlkem_poly512_t const *   a0,
                        fd_mlkem_poly512_t const *   a1,
                        fd_mlkem_poly512_t const *   a2,
                        fd_mlkem_mulcache512_t const b_cache[ 3 ] ) {
  wws_t const vq    = wws_bcast( FD_MLKEM_Q    );
  wws_t const vqinv = wws_bcast( FD_MLKEM_QINV );

  for( ulong i=0UL; i<8UL; i++ ) {
    ulong off = 32UL * i;
    wws_t va0 = wws_ld( a0->coeff + off );
    wws_t va1 = wws_ld( a1->coeff + off );
    wws_t va2 = wws_ld( a2->coeff + off );

    wwi_t acc0 = wws_madd_wwi    (       va0, wws_ld( b_cache[ 0 ].ec + off ) );
    acc0       = wws_madd_acc_wwi( acc0, va1, wws_ld( b_cache[ 1 ].ec + off ) );
    acc0       = wws_madd_acc_wwi( acc0, va2, wws_ld( b_cache[ 2 ].ec + off ) );

    wwi_t acc1 = wws_madd_wwi    (       va0, wws_ld( b_cache[ 0 ].sw + off ) );
    acc1       = wws_madd_acc_wwi( acc1, va1, wws_ld( b_cache[ 1 ].sw + off ) );
    acc1       = wws_madd_acc_wwi( acc1, va2, wws_ld( b_cache[ 2 ].sw + off ) );

    /* Interleave low 16 bits and high 16 bits of (acc0, acc1) -> 32 lanes */
    wws_t lo = wws_if( 0xAAAAAAAAU, wwi_shl( acc1, 16 ), acc0 );
    wws_t hi = wws_if( 0xAAAAAAAAU, acc1, wwi_shr( acc0, 16 ) );
    wws_t m  = wws_mullo( lo, vqinv );
    wws_t t  = wws_mulhi( m,  vq    );
    wws_st( r->coeff + off, wws_sub( hi, t ) );
  }
}

/* Vectorized polynomial arithmetic and canonical reduction */

static inline void
fd_mlkem512_poly_add( fd_mlkem_poly512_t *       r,
                      fd_mlkem_poly512_t const * a,
                      fd_mlkem_poly512_t const * b ) {
  for( ulong i=0UL; i<8UL; i++ ) {
    wws_st( r->coeff + 32UL*i, wws_add( wws_ld( a->coeff + 32UL*i ), wws_ld( b->coeff + 32UL*i ) ) );
  }
}

static inline void
fd_mlkem512_poly_sub_reduce_pos( fd_mlkem_poly512_t *       r,
                                 fd_mlkem_poly512_t const * a,
                                 fd_mlkem_poly512_t const * b ) {
  wws_t const vq = wws_bcast( FD_MLKEM_Q );
  for( ulong i=0UL; i<8UL; i++ ) {
    wws_t d = wws_sub( wws_ld( a->coeff + 32UL*i ), wws_ld( b->coeff + 32UL*i ) );
    wws_st( r->coeff + 32UL*i, fd_mlkem512_cmod_q( d, vq ) );
  }
}

static inline void
fd_mlkem512_poly_add_reduce_pos( fd_mlkem_poly512_t *       r,
                                 fd_mlkem_poly512_t const * a,
                                 fd_mlkem_poly512_t const * b ) {
  wws_t const vq = wws_bcast( FD_MLKEM_Q );
  for( ulong i=0UL; i<8UL; i++ ) {
    wws_t s = wws_add( wws_ld( a->coeff + 32UL*i ), wws_ld( b->coeff + 32UL*i ) );
    wws_st( r->coeff + 32UL*i, fd_mlkem512_cmod_q( s, vq ) );
  }
}

/* Table-free AVX-512VBMI + AVX-512VBMI2 rejection sampling:
   Unpacks 12-bit candidates from `buf[0..buflen)` (buflen a multiple of
   24) and appends accepted values (< 3329) to `out[ctr..]` until either
   ctr >= 256 or the buffer is exhausted.  `out` must hold at least 288
   shorts so a full 32-lane store at ctr < 256 never overflows. */

static inline ulong
fd_mlkem512_rej_uniform_buf( short         out[ 288 ],
                             ulong         ctr,
                             uchar const * buf,
                             ulong         buflen ) {
#if defined(__AVX512VBMI__) && defined(__AVX512VBMI2__)
  wwb_t const idx = wwb(
     0, 1, 1, 2,  3, 4, 4, 5,  6, 7, 7, 8,  9,10,10,11,
    12,13,13,14, 15,16,16,17, 18,19,19,20, 21,22,22,23,
    24,25,25,26, 27,28,28,29, 30,31,31,32, 33,34,34,35,
    36,37,37,38, 39,40,40,41, 42,43,43,44, 45,46,46,47 );
  wwh_t const vq     = wwh_bcast( FD_MLKEM_Q );
  wwh_t const mask12 = wwh_bcast( 0x0FFF );

  ulong off = 0UL;
  while( ctr < 256UL && off + 48UL <= buflen ) {
    wwb_t raw  = wwb_ldu_ifz( 0x0000FFFFFFFFFFFFUL, buf + off );
    wwh_t x    = wwb_permute( idx, raw );
    x          = wwh_shr_if( 0xAAAAAAAAU, x, 4, x );
    wwh_t cand = wwh_and( x, mask12 );
    uint  m    = wwh_lt( cand, vq );
    wws_stu( out + ctr, wwh_compress( m, cand ) );
    ctr += (ulong)fd_uint_popcnt( m );
    off += 48UL;
  }
  if( ctr < 256UL && off + 24UL <= buflen ) {
    wwb_t raw  = wwb_ldu_ifz( 0x0000000000FFFFFFUL, buf + off );
    wwh_t x    = wwb_permute( idx, raw );
    x          = wwh_shr_if( 0x0000AAAAU, x, 4, x );
    wwh_t cand = wwh_and( x, mask12 );
    uint  m    = wwh_lt_if( 0x0000FFFFU, cand, vq );
    wws_stu( out + ctr, wwh_compress( m, cand ) );
    ctr += (ulong)fd_uint_popcnt( m );
  }
  return ctr;
#else
  for( ulong off=0UL; off<buflen && ctr<256UL; off+=3UL ) {
    ushort d1 = (ushort)( (ushort)buf[ off ] | (((ushort)buf[ off+1UL ] & 0x0FU) << 8) );
    ushort d2 = (ushort)( ((ushort)buf[ off+1UL ] >> 4) | ((ushort)buf[ off+2UL ] << 4) );
    if( d1 < (ushort)FD_MLKEM_Q ) out[ ctr++ ] = (short)d1;
    if( d2 < (ushort)FD_MLKEM_Q && ctr < 256UL ) out[ ctr++ ] = (short)d2;
  }
  return ctr;
#endif
}

/* Vectorized SamplePolyCBD_2 from 128 PRF output bytes -> 256 int16
   coefficients in [-2, 2].  Uses vpshufb 4-bit nibble LUT. */

static inline void FD_FN_SENSITIVE
fd_mlkem512_cbd_eta2_from_buf( fd_mlkem_poly512_t * r,
                               uchar const          buf[ 128 ] ) {
  wwb_t const lut = wwb_bcast_hex(
    0, 1, 1, 2, (uchar)-1, 0, 0, 1, (uchar)-1, 0, 0, 1, (uchar)-2, (uchar)-1, (uchar)-1, 0 );
  wwb_t const mask0f = wwb_bcast( 0x0F );
#if defined(__AVX512VBMI__)
  wwb_t const idx0 = wwb(
     0,64, 1,65, 2,66, 3,67, 4,68, 5,69, 6,70, 7,71,
     8,72, 9,73,10,74,11,75,12,76,13,77,14,78,15,79,
    16,80,17,81,18,82,19,83,20,84,21,85,22,86,23,87,
    24,88,25,89,26,90,27,91,28,92,29,93,30,94,31,95 );
  wwb_t const idx1 = wwb(
    32, 96,33, 97,34, 98,35, 99,36,100,37,101,38,102,39,103,
    40,104,41,105,42,106,43,107,44,108,45,109,46,110,47,111,
    48,112,49,113,50,114,51,115,52,116,53,117,54,118,55,119,
    56,120,57,121,58,122,59,123,60,124,61,125,62,126,63,127 );

  for( ulong half=0UL; half<2UL; half++ ) {
    wwb_t raw = wwb_ldu( buf + 64UL*half );
    wwb_t ce  = wwb_shuffle( lut, wwb_and( raw, mask0f ) );
    wwb_t co  = wwb_shuffle( lut, wwb_and( wwh_shr( raw, 4 ), mask0f ) );
    wwb_t p0  = wwb_select( idx0, ce, co );
    wwb_t p1  = wwb_select( idx1, ce, co );
    wws_st( r->coeff + 128UL*half +  0UL, wws_from_wb( wwb_lo_wb( p0 ) ) );
    wws_st( r->coeff + 128UL*half + 32UL, wws_from_wb( wwb_hi_wb( p0 ) ) );
    wws_st( r->coeff + 128UL*half + 64UL, wws_from_wb( wwb_lo_wb( p1 ) ) );
    wws_st( r->coeff + 128UL*half + 96UL, wws_from_wb( wwb_hi_wb( p1 ) ) );
  }
#else
  for( ulong i=0UL; i<32UL; i++ ) {
    uint t = FD_LOAD( uint, buf + 4UL*i );
    uint d = (t & 0x55555555U) + ((t >> 1) & 0x55555555U);
    for( ulong j=0UL; j<8UL; j++ ) {
      short a = (short)((d >> (4UL*j      )) & 3U);
      short b = (short)((d >> (4UL*j + 2UL)) & 3U);
      r->coeff[ 8UL*i + j ] = (short)(a - b);
    }
  }
#endif
}

/* Vectorized ByteEncode_12: packs 256 canonical coeffs in [0, 3328]
   into 384 bytes (8 chunks of 32 coeffs -> 48 bytes). */

static inline void
fd_mlkem512_tobytes( uchar                      out[ 384 ],
                     fd_mlkem_poly512_t const * p ) {
#if defined(__AVX512VBMI__)
  wwi_t const pack_mul = wwi_bcast( (4096 << 16) | 1 );
  wwb_t const idx = wwb(
     0, 1, 2,  4, 5, 6,  8, 9,10, 12,13,14, 16,17,18, 20,
    21,22,24, 25,26,28, 29,30,32, 33,34,36, 37,38,40, 41,
    42,44,45, 46,48,49, 50,52,53, 54,56,57, 58,60,61, 62,
     0, 0, 0,  0, 0, 0,  0, 0, 0,  0, 0, 0,  0, 0, 0,  0 );
  for( ulong i=0UL; i<8UL; i++ ) {
    wws_t v   = wws_ld( p->coeff + 32UL*i );
    wwi_t p24 = wws_madd_wwi( v, pack_mul );
    wwb_t b48 = wwb_permute( idx, p24 );
    wwb_stu_if( 0x0000FFFFFFFFFFFFUL, out + 48UL*i, b48 );
  }
#else
  for( ulong i=0UL; i<128UL; i++ ) {
    ushort t0 = (ushort)p->coeff[ 2UL*i       ];
    ushort t1 = (ushort)p->coeff[ 2UL*i + 1UL ];
    out[ 3UL*i       ] = (uchar)(t0);
    out[ 3UL*i + 1UL ] = (uchar)((t0 >> 8) | (t1 << 4));
    out[ 3UL*i + 2UL ] = (uchar)(t1 >> 4);
  }
#endif
}

/* Vectorized ByteDecode_12 fused with FIPS 203 Section 7.2 modulus
   check (all 256 coefficients strictly < 3329).  Returns 0 if valid,
   non-zero otherwise. */

static inline uint
fd_mlkem512_frombytes_check( fd_mlkem_poly512_t * r,
                             uchar const          in[ 384 ] ) {
#if defined(__AVX512VBMI__)
  wwb_t const idx = wwb(
     0, 1, 1, 2,  3, 4, 4, 5,  6, 7, 7, 8,  9,10,10,11,
    12,13,13,14, 15,16,16,17, 18,19,19,20, 21,22,22,23,
    24,25,25,26, 27,28,28,29, 30,31,31,32, 33,34,34,35,
    36,37,37,38, 39,40,40,41, 42,43,43,44, 45,46,46,47 );
  wwh_t const vq     = wwh_bcast( FD_MLKEM_Q );
  wwh_t const mask12 = wwh_bcast( 0x0FFF );
  uint bad = 0U;

  for( ulong i=0UL; i<8UL; i++ ) {
    wwb_t raw  = wwb_ldu_ifz( 0x0000FFFFFFFFFFFFUL, in + 48UL*i );
    wwh_t x    = wwb_permute( idx, raw );
    x          = wwh_shr_if( 0xAAAAAAAAU, x, 4, x );
    wwh_t coef = wwh_and( x, mask12 );
    bad |= wwh_ge( coef, vq );
    wws_st( r->coeff + 32UL*i, coef );
  }
  FD_COMPILER_FORGET( bad );
  return bad;
#else
  uint bad = 0U;
  for( ulong i=0UL; i<128UL; i++ ) {
    ushort b0 = (ushort)in[ 3UL*i       ];
    ushort b1 = (ushort)in[ 3UL*i + 1UL ];
    ushort b2 = (ushort)in[ 3UL*i + 2UL ];
    ushort c0 = (ushort)( b0       | ((b1 & 0x0FU) << 8));
    ushort c1 = (ushort)((b1 >> 4) | ( b2          << 4));
    r->coeff[ 2UL*i       ] = (short)c0;
    r->coeff[ 2UL*i + 1UL ] = (short)c1;
    bad |= (uint)(c0 >= (ushort)FD_MLKEM_Q) | (uint)(c1 >= (ushort)FD_MLKEM_Q);
  }
  FD_COMPILER_FORGET( bad );
  return bad;
#endif
}

/* Vectorized message encoding/decoding (d = 1):
   Compress_1(x) == 1 iff 833 <= x <= 2496, i.e., (uint16)(x - 833) < 1664. */

static inline void FD_FN_SENSITIVE
fd_mlkem512_poly_to_msg( uchar                      msg[ 32 ],
                         fd_mlkem_poly512_t const * a ) {
  wwh_t const v833  = wwh_bcast( 833  );
  wwh_t const v1664 = wwh_bcast( 1664 );
  for( ulong i=0UL; i<8UL; i++ ) {
    wwh_t v = wws_ld( a->coeff + 32UL*i );
    uint  m = wwh_lt( wwh_sub( v, v833 ), v1664 );
    FD_STORE( uint, msg + 4UL*i, m );
  }
}

static inline void FD_FN_SENSITIVE
fd_mlkem512_poly_from_msg( fd_mlkem_poly512_t * r,
                           uchar const          msg[ 32 ] ) {
  wws_t const v1665 = wws_bcast( 1665 );
  for( ulong i=0UL; i<8UL; i++ ) {
    uint m = FD_LOAD( uint, msg + 4UL*i );
    wws_st( r->coeff + 32UL*i, wws_notczero( m, v1665 ) );
  }
}

/* Vectorized exact Compress_4 and Decompress_4:
   For x in [0, 3328]: (((x * 630) >> 16) + 1) >> 1 & 15 == Compress_4(x).
   For y in [0, 15]:   vpmulhrsw(y << 11, 3329) == (3329*y + 8) >> 4. */

static inline void
fd_mlkem512_poly_compress_d4( uchar                      out[ 128 ],
                              fd_mlkem_poly512_t const * a ) {
  wwh_t const v630     = wwh_bcast( 630 );
  wwh_t const v1       = wwh_one();
  wwh_t const v15      = wwh_bcast( 15 );
  wwi_t const pack_mul = wwi_bcast( (16 << 16) | 1 );

  for( ulong i=0UL; i<8UL; i++ ) {
    wwh_t v = wws_ld( a->coeff + 32UL*i );
    wwh_t t = wwh_mulhi( v, v630 );
    t = wwh_and( wwh_shr( wwh_add( t, v1 ), 1 ), v15 );
    wwi_t p = wws_madd_wwi( t, pack_mul );
    vb_stu( out + 16UL*i, wwi_to_vb( p ) );
  }
}

static inline void
fd_mlkem512_poly_decompress_d4( fd_mlkem_poly512_t * r,
                                uchar const          in[ 128 ] ) {
  wws_t const vq     = wws_bcast( FD_MLKEM_Q );
  wwh_t const mask0f = wwh_bcast( 0x000F );
#if defined(__AVX512VBMI__)
  wwb_t const idx = wwb(
     0,0, 0,0,  1,0, 1,0,  2,0, 2,0,  3,0, 3,0,
     4,0, 4,0,  5,0, 5,0,  6,0, 6,0,  7,0, 7,0,
     8,0, 8,0,  9,0, 9,0, 10,0,10,0, 11,0,11,0,
    12,0,12,0, 13,0,13,0, 14,0,14,0, 15,0,15,0 );
  for( ulong i=0UL; i<8UL; i++ ) {
    wwb_t raw = wwb_zext_vb( vb_ldu( in + 16UL*i ) );
    wwh_t x   = wwb_permute_ifz( 0x5555555555555555UL, idx, raw );
    x         = wwh_shr_if( 0xAAAAAAAAU, x, 4, x );
    wwh_t y   = wwh_and( x, mask0f );
    wws_st( r->coeff + 32UL*i, wws_mulhrs( wws_shl( y, 11 ), vq ) );
  }
#else
  for( ulong i=0UL; i<128UL; i++ ) {
    uint b = (uint)in[ i ];
    r->coeff[ 2UL*i       ] = fd_mlkem_decompress_d( b & 15U, 4U );
    r->coeff[ 2UL*i + 1UL ] = fd_mlkem_decompress_d( b >> 4,  4U );
  }
#endif
}

/* Vectorized exact Compress_10 and Decompress_10:
   For x in [0, 3328]:
     ((x * 161271 + 262000) >> 19) & 1023 == Compress_10(x) (signed 32-bit, max < 2^30).
   For y in [0, 1023]:
     vpmulhrsw(y << 5, 3329) == (3329*y + 512) >> 10. */

static inline void
fd_mlkem512_poly_compress_d10( uchar                      out[ 320 ],
                               fd_mlkem_poly512_t const * a ) {
  wwi_t const vm     = wwi_bcast( 161271 );
  wwi_t const vc     = wwi_bcast( 262000 );
  wwi_t const m10    = wwi_bcast( 0x3FF  );
  wwi_t const pmul10 = wwi_bcast( (1024 << 16) | 1 );
  wwv_t const m20_lo = wwv_bcast( 0x00000000000FFFFFUL );
  wwv_t const m20_hi = wwv_bcast( 0x000000FFFFF00000UL );
#if defined(__AVX512VBMI__)
  wwb_t const idx40 = wwb(
     0, 1, 2, 3, 4,  8, 9,10,11,12, 16,17,18,19,20, 24,
    25,26,27,28,32, 33,34,35,36,40, 41,42,43,44,48, 49,
    50,51,52,56,57, 58,59,60, 0, 0,  0, 0, 0, 0, 0,  0,
     0, 0, 0, 0, 0,  0, 0, 0, 0, 0,  0, 0, 0, 0, 0,  0 );
#endif

  for( ulong i=0UL; i<8UL; i++ ) {
    wwh_t v  = wws_ld( a->coeff + 32UL*i );
    wwi_t lo = wwh_to_wwi_lo( v );
    wwi_t hi = wwh_to_wwi_hi( v );

    lo = wwi_and( wwi_shru( wwi_add( wwi_mul( lo, vm ), vc ), 19 ), m10 );
    hi = wwi_and( wwi_shru( wwi_add( wwi_mul( hi, vm ), vc ), 19 ), m10 );

    wws_t p16 = wws_pack_ws( wwi_to_ws( lo ), wwi_to_ws( hi ) );

    /* Pack pairs of 10-bit values -> 20-bit u32 -> 40-bit u64 */
    wwv_t p20 = wws_madd_wwi( p16, pmul10 );
    wwv_t p40 = wwv_or( wwv_and( p20, m20_lo ),
                        wwv_and( wwv_shr( p20, 12 ), m20_hi ) );
#if defined(__AVX512VBMI__)
    wwb_t b40 = wwb_permute( idx40, p40 );
    wwb_stu_if( 0x000000FFFFFFFFFFUL, out + 40UL*i, b40 );
#else
    ulong lanes[ 8 ] WW_ATTR;
    wwv_st( lanes, p40 );
    for( ulong j=0UL; j<8UL; j++ ) {
      ulong w = lanes[ j ];
      out[ 40UL*i + 5UL*j + 0UL ] = (uchar)(w      );
      out[ 40UL*i + 5UL*j + 1UL ] = (uchar)(w >>  8);
      out[ 40UL*i + 5UL*j + 2UL ] = (uchar)(w >> 16);
      out[ 40UL*i + 5UL*j + 3UL ] = (uchar)(w >> 24);
      out[ 40UL*i + 5UL*j + 4UL ] = (uchar)(w >> 32);
    }
#endif
  }
}

static inline void
fd_mlkem512_poly_decompress_d10( fd_mlkem_poly512_t * r,
                                 uchar const          in[ 320 ] ) {
#if defined(__AVX512VBMI__)
  wwb_t const idx = wwb(
     0, 1, 1, 2, 2, 3, 3, 4,   5, 6, 6, 7, 7, 8, 8, 9,
    10,11,11,12,12,13,13,14,  15,16,16,17,17,18,18,19,
    20,21,21,22,22,23,23,24,  25,26,26,27,27,28,28,29,
    30,31,31,32,32,33,33,34,  35,36,36,37,37,38,38,39 );
  wwh_t const shifts = wwv_bcast( 0x0006000400020000UL );
  wwh_t const mask10 = wwh_bcast( 0x03FF );
  wws_t const vq     = wws_bcast( FD_MLKEM_Q );

  for( ulong i=0UL; i<8UL; i++ ) {
    wwb_t raw = wwb_ldu_ifz( 0x000000FFFFFFFFFFUL, in + 40UL*i );
    wwh_t x   = wwb_permute( idx, raw );
    wwh_t y   = wwh_and( wwh_shr_vector( x, shifts ), mask10 );
    wws_st( r->coeff + 32UL*i, wws_mulhrs( wws_shl( y, 5 ), vq ) );
  }
#else
  for( ulong i=0UL; i<64UL; i++ ) {
    ulong v = (ulong)in[ 5UL*i ]
            | ((ulong)in[ 5UL*i + 1UL ] <<  8)
            | ((ulong)in[ 5UL*i + 2UL ] << 16)
            | ((ulong)in[ 5UL*i + 3UL ] << 24)
            | ((ulong)in[ 5UL*i + 4UL ] << 32);
    r->coeff[ 4UL*i       ] = fd_mlkem_decompress_d( (uint)( v        & 1023UL), 10U );
    r->coeff[ 4UL*i + 1UL ] = fd_mlkem_decompress_d( (uint)((v >> 10) & 1023UL), 10U );
    r->coeff[ 4UL*i + 2UL ] = fd_mlkem_decompress_d( (uint)((v >> 20) & 1023UL), 10U );
    r->coeff[ 4UL*i + 3UL ] = fd_mlkem_decompress_d( (uint)((v >> 30) & 1023UL), 10U );
  }
#endif
}

#endif /* HEADER_fd_src_ballet_mlkem_avx512_fd_mlkem_poly_h */

#ifndef HEADER_fd_src_ballet_mldsa_fd_mldsa_private_h
#define HEADER_fd_src_ballet_mldsa_fd_mldsa_private_h

#include "fd_mldsa.h"
#include "../keccak256/fd_shake_private.h"

/* FIPS 204 ML-DSA-44 parameters */

#define FD_MLDSA_Q           (8380417)
#define FD_MLDSA_D           (13)
#define FD_MLDSA_N           (256UL)

#define FD_MLDSA44_K         (4UL)
#define FD_MLDSA44_L         (4UL)
#define FD_MLDSA44_ETA       (2)
#define FD_MLDSA44_TAU       (39UL)
#define FD_MLDSA44_BETA      (78)
#define FD_MLDSA44_GAMMA1    (131072)   /* 2^17 */
#define FD_MLDSA44_GAMMA2    (95232)    /* (q - 1) / 88 */
#define FD_MLDSA44_OMEGA     (80UL)
#define FD_MLDSA44_CTILDE_SZ (32UL)     /* lambda / 4 */

#define FD_MLDSA44_POLYT1_PACKED_SZ  (320UL)  /* 256 * 10 / 8 */
#define FD_MLDSA44_POLYT0_PACKED_SZ  (416UL)  /* 256 * 13 / 8 */
#define FD_MLDSA44_POLYETA_PACKED_SZ ( 96UL)  /* 256 *  3 / 8 */
#define FD_MLDSA44_POLYZ_PACKED_SZ   (576UL)  /* 256 * 18 / 8 */
#define FD_MLDSA44_POLYW1_PACKED_SZ  (192UL)  /* 256 *  6 / 8 */
#define FD_MLDSA44_HINT_PACKED_SZ    ( 84UL)  /* omega + k    */

/* 64-byte aligned polynomial representation (256 int32 coefficients). */

struct __attribute__((aligned(64))) fd_mldsa_poly {
  int coeff[ 256 ];
};
typedef struct fd_mldsa_poly fd_mldsa_poly_t;

/* Canonical reduction modulo q into [0, q-1]. */

static inline int
fd_mldsa_cmod_q( long x ) {
  long r = x % (long)FD_MLDSA_Q;
  if( r < 0L ) r += (long)FD_MLDSA_Q;
  return (int)r;
}

/* Centered reduction modulo q into [-(q-1)/2, (q-1)/2]. */

static inline int
fd_mldsa_center_q( int x ) {
  int r = fd_mldsa_cmod_q( (long)x );
  if( r > (FD_MLDSA_Q - 1) / 2 ) r -= FD_MLDSA_Q;
  return r;
}

/* Power2Round (FIPS 204 Algorithm 35): for r in [0, q-1],
   r = r1 * 2^13 + r0 with r0 in (-2^12, 2^12] and r1 in [0, 1023]. */

static inline int
fd_mldsa_power2round( int * r0_out,
                      int   r ) {
  int r1 = (r + 4095) >> 13;
  *r0_out = r - (r1 << 13);
  return r1;
}

/* Decompose (FIPS 204 Algorithm 36) for gamma2 = (q-1)/88 = 95232:
   for r in [0, q-1], returns r1 in [0, 43] and sets *r0_out in
   [-gamma2, gamma2] such that r = r1 * 2*gamma2 + r0 (mod q). */

static inline int
fd_mldsa_decompose( int * r0_out,
                    int   r ) {
  int r1 = (r + 127) >> 7;
  r1 = (r1 * 11275 + (1 << 23)) >> 24;
  r1 ^= ((43 - r1) >> 31) & r1;
  int r0 = r - r1 * (2 * FD_MLDSA44_GAMMA2);
  r0 -= (((FD_MLDSA_Q - 1) / 2 - r0) >> 31) & FD_MLDSA_Q;
  *r0_out = r0;
  return r1;
}

/* MakeHint (FIPS 204 Algorithm 39) in low/high form: given
   a0 = LowBits(w) - cs2 + ct0 and a1 = HighBits(w) where
   |LowBits(w) - cs2| < gamma2 - beta and |ct0| < gamma2,
   returns 1 iff HighBits(w - cs2 + ct0) != a1. */

static inline uint
fd_mldsa_make_hint( int a0,
                    int a1 ) {
  if( a0 > FD_MLDSA44_GAMMA2 || a0 < -FD_MLDSA44_GAMMA2 ||
      (a0 == -FD_MLDSA44_GAMMA2 && a1 != 0) ) {
    return 1U;
  }
  return 0U;
}

/* UseHint (FIPS 204 Algorithm 40) for gamma2 = (q-1)/88 = 95232 (m=44):
   recovers HighBits(r + z) from r in [0, q-1] and hint bit h in {0,1}. */

static inline int
fd_mldsa_use_hint( int  r,
                   uint h ) {
  int r0;
  int r1 = fd_mldsa_decompose( &r0, r );
  if( h == 0U ) return r1;
  if( r0 > 0 ) return (r1 == 43) ? 0 : (r1 + 1);
  return (r1 == 0) ? 43 : (r1 - 1);
}

/* Portable polynomial packing / unpacking (FIPS 204 Section 7.1) */

/* SimpleBitPack(t1, 10): 4 coeffs -> 5 bytes (320 bytes). */

static inline void
fd_mldsa_polyt1_pack( uchar                   out[ FD_MLDSA44_POLYT1_PACKED_SZ ],
                      fd_mldsa_poly_t const * a ) {
  for( ulong i=0UL; i<64UL; i++ ) {
    uint c0 = (uint)a->coeff[ 4UL*i + 0UL ];
    uint c1 = (uint)a->coeff[ 4UL*i + 1UL ];
    uint c2 = (uint)a->coeff[ 4UL*i + 2UL ];
    uint c3 = (uint)a->coeff[ 4UL*i + 3UL ];
    out[ 5UL*i + 0UL ] = (uchar)( c0       );
    out[ 5UL*i + 1UL ] = (uchar)((c0 >> 8) | (c1 << 2));
    out[ 5UL*i + 2UL ] = (uchar)((c1 >> 6) | (c2 << 4));
    out[ 5UL*i + 3UL ] = (uchar)((c2 >> 4) | (c3 << 6));
    out[ 5UL*i + 4UL ] = (uchar)( c3 >> 2  );
  }
}

static inline void
fd_mldsa_polyt1_unpack( fd_mldsa_poly_t * r,
                        uchar const       in[ FD_MLDSA44_POLYT1_PACKED_SZ ] ) {
  for( ulong i=0UL; i<64UL; i++ ) {
    uint b0 = (uint)in[ 5UL*i + 0UL ];
    uint b1 = (uint)in[ 5UL*i + 1UL ];
    uint b2 = (uint)in[ 5UL*i + 2UL ];
    uint b3 = (uint)in[ 5UL*i + 3UL ];
    uint b4 = (uint)in[ 5UL*i + 4UL ];
    r->coeff[ 4UL*i + 0UL ] = (int)(( b0       | (b1 << 8)) & 0x3FFU);
    r->coeff[ 4UL*i + 1UL ] = (int)(((b1 >> 2) | (b2 << 6)) & 0x3FFU);
    r->coeff[ 4UL*i + 2UL ] = (int)(((b2 >> 4) | (b3 << 4)) & 0x3FFU);
    r->coeff[ 4UL*i + 3UL ] = (int)(((b3 >> 6) | (b4 << 2)) & 0x3FFU);
  }
}

/* BitPack(t0, 2^12 - 1, 2^12): 8 coeffs -> 13 bytes (416 bytes). */

static inline void FD_FN_SENSITIVE
fd_mldsa_polyt0_pack( uchar                   out[ FD_MLDSA44_POLYT0_PACKED_SZ ],
                      fd_mldsa_poly_t const * a ) {
  for( ulong i=0UL; i<32UL; i++ ) {
    uint t[ 8 ];
    for( ulong j=0UL; j<8UL; j++ ) t[ j ] = (uint)(4096 - a->coeff[ 8UL*i + j ]);
    out[ 13UL*i +  0UL ] = (uchar)( t[0]        );
    out[ 13UL*i +  1UL ] = (uchar)((t[0] >>  8) | (t[1] << 5));
    out[ 13UL*i +  2UL ] = (uchar)( t[1] >>  3  );
    out[ 13UL*i +  3UL ] = (uchar)((t[1] >> 11) | (t[2] << 2));
    out[ 13UL*i +  4UL ] = (uchar)((t[2] >>  6) | (t[3] << 7));
    out[ 13UL*i +  5UL ] = (uchar)( t[3] >>  1  );
    out[ 13UL*i +  6UL ] = (uchar)((t[3] >>  9) | (t[4] << 4));
    out[ 13UL*i +  7UL ] = (uchar)( t[4] >>  4  );
    out[ 13UL*i +  8UL ] = (uchar)((t[4] >> 12) | (t[5] << 1));
    out[ 13UL*i +  9UL ] = (uchar)((t[5] >>  7) | (t[6] << 6));
    out[ 13UL*i + 10UL ] = (uchar)( t[6] >>  2  );
    out[ 13UL*i + 11UL ] = (uchar)((t[6] >> 10) | (t[7] << 3));
    out[ 13UL*i + 12UL ] = (uchar)( t[7] >>  5  );
  }
}

static inline void FD_FN_SENSITIVE
fd_mldsa_polyt0_unpack( fd_mldsa_poly_t * r,
                        uchar const       in[ FD_MLDSA44_POLYT0_PACKED_SZ ] ) {
  for( ulong i=0UL; i<32UL; i++ ) {
    uchar const * p = in + 13UL*i;
    uint t0 = ( (uint)p[ 0]       | ((uint)p[ 1] << 8)                    ) & 0x1FFFU;
    uint t1 = (((uint)p[ 1] >> 5) | ((uint)p[ 2] << 3) | ((uint)p[ 3] << 11)) & 0x1FFFU;
    uint t2 = (((uint)p[ 3] >> 2) | ((uint)p[ 4] << 6)                    ) & 0x1FFFU;
    uint t3 = (((uint)p[ 4] >> 7) | ((uint)p[ 5] << 1) | ((uint)p[ 6] <<  9)) & 0x1FFFU;
    uint t4 = (((uint)p[ 6] >> 4) | ((uint)p[ 7] << 4) | ((uint)p[ 8] << 12)) & 0x1FFFU;
    uint t5 = (((uint)p[ 8] >> 1) | ((uint)p[ 9] << 7)                    ) & 0x1FFFU;
    uint t6 = (((uint)p[ 9] >> 6) | ((uint)p[10] << 2) | ((uint)p[11] << 10)) & 0x1FFFU;
    uint t7 = (((uint)p[11] >> 3) | ((uint)p[12] << 5)                    ) & 0x1FFFU;
    r->coeff[ 8UL*i + 0UL ] = 4096 - (int)t0;
    r->coeff[ 8UL*i + 1UL ] = 4096 - (int)t1;
    r->coeff[ 8UL*i + 2UL ] = 4096 - (int)t2;
    r->coeff[ 8UL*i + 3UL ] = 4096 - (int)t3;
    r->coeff[ 8UL*i + 4UL ] = 4096 - (int)t4;
    r->coeff[ 8UL*i + 5UL ] = 4096 - (int)t5;
    r->coeff[ 8UL*i + 6UL ] = 4096 - (int)t6;
    r->coeff[ 8UL*i + 7UL ] = 4096 - (int)t7;
  }
}

/* BitPack(s, eta=2, eta=2): 8 coeffs -> 3 bytes (96 bytes). */

static inline void FD_FN_SENSITIVE
fd_mldsa_polyeta_pack( uchar                   out[ FD_MLDSA44_POLYETA_PACKED_SZ ],
                       fd_mldsa_poly_t const * a ) {
  for( ulong i=0UL; i<32UL; i++ ) {
    uint t[ 8 ];
    for( ulong j=0UL; j<8UL; j++ ) t[ j ] = (uint)(FD_MLDSA44_ETA - a->coeff[ 8UL*i + j ]);
    out[ 3UL*i + 0UL ] = (uchar)( t[0]       | (t[1] << 3) | (t[2] << 6));
    out[ 3UL*i + 1UL ] = (uchar)((t[2] >> 2) | (t[3] << 1) | (t[4] << 4) | (t[5] << 7));
    out[ 3UL*i + 2UL ] = (uchar)((t[5] >> 1) | (t[6] << 2) | (t[7] << 5));
  }
}

static inline void FD_FN_SENSITIVE
fd_mldsa_polyeta_unpack( fd_mldsa_poly_t * r,
                         uchar const       in[ FD_MLDSA44_POLYETA_PACKED_SZ ] ) {
  for( ulong i=0UL; i<32UL; i++ ) {
    uint b0 = (uint)in[ 3UL*i + 0UL ];
    uint b1 = (uint)in[ 3UL*i + 1UL ];
    uint b2 = (uint)in[ 3UL*i + 2UL ];
    r->coeff[ 8UL*i + 0UL ] = FD_MLDSA44_ETA - (int)( b0        & 7U);
    r->coeff[ 8UL*i + 1UL ] = FD_MLDSA44_ETA - (int)((b0 >> 3)  & 7U);
    r->coeff[ 8UL*i + 2UL ] = FD_MLDSA44_ETA - (int)(((b0 >> 6) | (b1 << 2)) & 7U);
    r->coeff[ 8UL*i + 3UL ] = FD_MLDSA44_ETA - (int)((b1 >> 1)  & 7U);
    r->coeff[ 8UL*i + 4UL ] = FD_MLDSA44_ETA - (int)((b1 >> 4)  & 7U);
    r->coeff[ 8UL*i + 5UL ] = FD_MLDSA44_ETA - (int)(((b1 >> 7) | (b2 << 1)) & 7U);
    r->coeff[ 8UL*i + 6UL ] = FD_MLDSA44_ETA - (int)((b2 >> 2)  & 7U);
    r->coeff[ 8UL*i + 7UL ] = FD_MLDSA44_ETA - (int)((b2 >> 5)  & 7U);
  }
}

/* BitPack(z, gamma1 - 1, gamma1) for gamma1 = 2^17 (18 bits/coeff):
   4 coeffs -> 9 bytes (576 bytes). */

static inline void FD_FN_SENSITIVE
fd_mldsa_polyz_pack( uchar                   out[ FD_MLDSA44_POLYZ_PACKED_SZ ],
                     fd_mldsa_poly_t const * a ) {
  for( ulong i=0UL; i<64UL; i++ ) {
    uint t0 = (uint)(FD_MLDSA44_GAMMA1 - a->coeff[ 4UL*i + 0UL ]);
    uint t1 = (uint)(FD_MLDSA44_GAMMA1 - a->coeff[ 4UL*i + 1UL ]);
    uint t2 = (uint)(FD_MLDSA44_GAMMA1 - a->coeff[ 4UL*i + 2UL ]);
    uint t3 = (uint)(FD_MLDSA44_GAMMA1 - a->coeff[ 4UL*i + 3UL ]);
    out[ 9UL*i + 0UL ] = (uchar)( t0        );
    out[ 9UL*i + 1UL ] = (uchar)( t0 >>  8  );
    out[ 9UL*i + 2UL ] = (uchar)((t0 >> 16) | (t1 << 2));
    out[ 9UL*i + 3UL ] = (uchar)( t1 >>  6  );
    out[ 9UL*i + 4UL ] = (uchar)((t1 >> 14) | (t2 << 4));
    out[ 9UL*i + 5UL ] = (uchar)( t2 >>  4  );
    out[ 9UL*i + 6UL ] = (uchar)((t2 >> 12) | (t3 << 6));
    out[ 9UL*i + 7UL ] = (uchar)( t3 >>  2  );
    out[ 9UL*i + 8UL ] = (uchar)( t3 >> 10  );
  }
}

static inline void
fd_mldsa_polyz_unpack( fd_mldsa_poly_t * r,
                       uchar const       in[ FD_MLDSA44_POLYZ_PACKED_SZ ] ) {
  for( ulong i=0UL; i<64UL; i++ ) {
    uchar const * p = in + 9UL*i;
    uint t0 = ( (uint)p[0]       | ((uint)p[1] << 8) | ((uint)p[2] << 16)) & 0x3FFFFU;
    uint t1 = (((uint)p[2] >> 2) | ((uint)p[3] << 6) | ((uint)p[4] << 14)) & 0x3FFFFU;
    uint t2 = (((uint)p[4] >> 4) | ((uint)p[5] << 4) | ((uint)p[6] << 12)) & 0x3FFFFU;
    uint t3 = (((uint)p[6] >> 6) | ((uint)p[7] << 2) | ((uint)p[8] << 10)) & 0x3FFFFU;
    r->coeff[ 4UL*i + 0UL ] = FD_MLDSA44_GAMMA1 - (int)t0;
    r->coeff[ 4UL*i + 1UL ] = FD_MLDSA44_GAMMA1 - (int)t1;
    r->coeff[ 4UL*i + 2UL ] = FD_MLDSA44_GAMMA1 - (int)t2;
    r->coeff[ 4UL*i + 3UL ] = FD_MLDSA44_GAMMA1 - (int)t3;
  }
}

/* SimpleBitPack(w1, 6): 4 coeffs -> 3 bytes (192 bytes). */

static inline void
fd_mldsa_polyw1_pack( uchar                   out[ FD_MLDSA44_POLYW1_PACKED_SZ ],
                      fd_mldsa_poly_t const * a ) {
  for( ulong i=0UL; i<64UL; i++ ) {
    uint c0 = (uint)a->coeff[ 4UL*i + 0UL ];
    uint c1 = (uint)a->coeff[ 4UL*i + 1UL ];
    uint c2 = (uint)a->coeff[ 4UL*i + 2UL ];
    uint c3 = (uint)a->coeff[ 4UL*i + 3UL ];
    out[ 3UL*i + 0UL ] = (uchar)( c0       | (c1 << 6));
    out[ 3UL*i + 1UL ] = (uchar)((c1 >> 2) | (c2 << 4));
    out[ 3UL*i + 2UL ] = (uchar)((c2 >> 4) | (c3 << 2));
  }
}

/* HintBitPack (FIPS 204 Algorithm 20) & HintBitUnpack (Algorithm 21). */

static inline void
fd_mldsa_hint_pack( uchar                 out[ FD_MLDSA44_HINT_PACKED_SZ ],
                    fd_mldsa_poly_t const h  [ FD_MLDSA44_K ] ) {
  fd_memset( out, 0, FD_MLDSA44_HINT_PACKED_SZ );
  ulong idx = 0UL;
  for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
    for( ulong j=0UL; j<256UL; j++ ) {
      if( h[ i ].coeff[ j ] != 0 ) out[ idx++ ] = (uchar)j;
    }
    out[ FD_MLDSA44_OMEGA + i ] = (uchar)idx;
  }
}

static inline int
fd_mldsa_hint_unpack( fd_mldsa_poly_t h [ FD_MLDSA44_K ],
                      uchar const     in[ FD_MLDSA44_HINT_PACKED_SZ ] ) {
  fd_memset( h, 0, FD_MLDSA44_K * sizeof(fd_mldsa_poly_t) );
  ulong idx = 0UL;
  for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
    ulong end = (ulong)in[ FD_MLDSA44_OMEGA + i ];
    if( FD_UNLIKELY( end < idx || end > FD_MLDSA44_OMEGA ) ) return -1;
    ulong first = idx;
    while( idx < end ) {
      if( FD_UNLIKELY( idx > first && in[ idx ] <= in[ idx - 1UL ] ) ) return -1;
      h[ i ].coeff[ in[ idx ] ] = 1;
      idx++;
    }
  }
  for( ulong j=idx; j<FD_MLDSA44_OMEGA; j++ ) {
    if( FD_UNLIKELY( in[ j ] != 0 ) ) return -1;
  }
  return 0;
}

/* Check infinity norm: returns 0 if all |coeff| < bound, non-zero
   otherwise.  Assumes coefficients are already centered (e.g. in
   (-q/2, q/2] or small). */

static inline uint
fd_mldsa_poly_chknorm( fd_mldsa_poly_t const * p,
                       int                     bound ) {
  uint bad = 0U;
  for( ulong i=0UL; i<256UL; i++ ) {
    int c = p->coeff[ i ];
    int m = c >> 31;
    int a = (c ^ m) - m; /* |c| */
    bad |= (uint)(a >= bound);
  }
  FD_COMPILER_FORGET( bad );
  return bad;
}

#endif /* HEADER_fd_src_ballet_mldsa_fd_mldsa_private_h */

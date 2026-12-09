#ifndef HEADER_fd_src_ballet_mlkem_fd_mlkem_private_h
#define HEADER_fd_src_ballet_mlkem_fd_mlkem_private_h

#include "fd_mlkem.h"
#include "../keccak256/fd_shake_private.h"

#define FD_MLKEM_Q          (3329)
#define FD_MLKEM768_K       (  3UL)
#define FD_MLKEM768_DU_SZ   (320UL)
#define FD_MLKEM768_DV_SZ   (128UL)

/* 32-byte aligned polynomial and mulcache representations required by
   s2n-bignum's x86-64 AVX2 routines (which use vmovdqa). */

struct __attribute__((aligned(32))) fd_mlkem_poly {
  short coeff[ 256 ];
};
typedef struct fd_mlkem_poly fd_mlkem_poly_t;

struct __attribute__((aligned(32))) fd_mlkem_mulcache {
  short coeff[ 128 ];
};
typedef struct fd_mlkem_mulcache fd_mlkem_mulcache_t;

/* FIPS 202 / FIPS 203 Section 4.1 symmetric primitives built on
   fd_keccak256_core (Keccak-f[1600]). */

#define FD_MLKEM_SHA3_256_RATE FD_SHA3_256_RATE
#define FD_MLKEM_SHA3_512_RATE FD_SHA3_512_RATE
#define FD_MLKEM_SHAKE128_RATE FD_SHAKE128_RATE
#define FD_MLKEM_SHAKE256_RATE FD_SHAKE256_RATE

/* H(s) := SHA3-256(s) */

static inline void FD_FN_SENSITIVE
fd_mlkem_sha3_256( uchar         out[ 32 ],
                   uchar const * in,
                   ulong         in_sz ) {
  ulong state[ 25 ] = {0};
  uchar * sb = (uchar *)state;
  ulong off = 0UL;
  while( in_sz - off >= FD_MLKEM_SHA3_256_RATE ) {
    for( ulong i=0UL; i<FD_MLKEM_SHA3_256_RATE; i++ ) sb[ i ] ^= in[ off + i ];
    fd_keccak256_core( state );
    off += FD_MLKEM_SHA3_256_RATE;
  }
  ulong rem = in_sz - off;
  for( ulong i=0UL; i<rem; i++ ) sb[ i ] ^= in[ off + i ];
  sb[ rem ]                        ^= (uchar)0x06;
  sb[ FD_MLKEM_SHA3_256_RATE-1UL ] ^= (uchar)0x80;
  fd_keccak256_core( state );
  fd_memcpy( out, sb, 32UL );
  fd_memzero_explicit( state, sizeof(state) );
}

/* G(d || k) := SHA3-512(d || k) where d is 32 bytes and k is 1 byte.
   33 bytes < 72-byte rate, so this requires a single permutation. */

static inline void FD_FN_SENSITIVE
fd_mlkem_g_33( uchar       out[ 64 ],
               uchar const d  [ 32 ],
               uchar       k_byte ) {
  ulong state[ 25 ] = {0};
  uchar * sb = (uchar *)state;
  fd_memcpy( sb, d, 32UL );
  sb[ 32 ]                         = k_byte;
  sb[ 33 ]                         = (uchar)0x06;
  sb[ FD_MLKEM_SHA3_512_RATE-1UL ] = (uchar)0x80;
  fd_keccak256_core( state );
  fd_memcpy( out, sb, 64UL );
  fd_memzero_explicit( state, sizeof(state) );
}

/* G(a || b) := SHA3-512(a || b) where a and b are 32 bytes each.
   64 bytes < 72-byte rate, so this requires a single permutation. */

static inline void FD_FN_SENSITIVE
fd_mlkem_g_64( uchar       out[ 64 ],
               uchar const a  [ 32 ],
               uchar const b  [ 32 ] ) {
  ulong state[ 25 ] = {0};
  uchar * sb = (uchar *)state;
  fd_memcpy( sb,        a, 32UL );
  fd_memcpy( sb + 32UL, b, 32UL );
  sb[ 64 ]                         = (uchar)0x06;
  sb[ FD_MLKEM_SHA3_512_RATE-1UL ] = (uchar)0x80;
  fd_keccak256_core( state );
  fd_memcpy( out, sb, 64UL );
  fd_memzero_explicit( state, sizeof(state) );
}

/* J(z || ct) := SHAKE256(z || ct, 32) where z is 32 bytes. */

static inline void FD_FN_SENSITIVE
fd_mlkem_j( uchar         out[ 32 ],
            uchar const   z  [ 32 ],
            uchar const * ct,
            ulong         ct_sz ) {
  ulong state[ 25 ] = {0};
  uchar * sb = (uchar *)state;
  fd_memcpy( sb, z, 32UL );
  ulong pos = 32UL;
  for( ulong i=0UL; i<ct_sz; i++ ) {
    sb[ pos++ ] ^= ct[ i ];
    if( pos == FD_MLKEM_SHAKE256_RATE ) {
      fd_keccak256_core( state );
      pos = 0UL;
    }
  }
  sb[ pos ]                        ^= (uchar)0x1F;
  sb[ FD_MLKEM_SHAKE256_RATE-1UL ] ^= (uchar)0x80;
  fd_keccak256_core( state );
  fd_memcpy( out, sb, 32UL );
  fd_memzero_explicit( state, sizeof(state) );
}

/* FIPS 203 Algorithm 8: SamplePolyCBD_2(PRF_2(sigma, nonce)) */

static inline void FD_FN_SENSITIVE
fd_mlkem_cbd_eta2( fd_mlkem_poly_t * r,
                   uchar const       sigma[ 32 ],
                   uchar             nonce ) {
  ulong state[ 25 ] = {0};
  uchar * sb = (uchar *)state;
  fd_memcpy( sb, sigma, 32UL );
  sb[ 32 ]                         = nonce;
  sb[ 33 ]                         = (uchar)0x1F;
  sb[ FD_MLKEM_SHAKE256_RATE-1UL ] = (uchar)0x80;
  fd_keccak256_core( state );
  /* 128 bytes needed < 136-byte rate: read directly from state. */
  for( ulong i=0UL; i<32UL; i++ ) {
    uint t = FD_LOAD( uint, sb + 4UL*i );
    uint d = (t & 0x55555555U) + ((t >> 1) & 0x55555555U);
    for( ulong j=0UL; j<8UL; j++ ) {
      short a = (short)((d >> (4UL*j      )) & 3U);
      short b = (short)((d >> (4UL*j + 2UL)) & 3U);
      r->coeff[ 8UL*i + j ] = (short)(a - b);
    }
  }
  fd_memzero_explicit( state, sizeof(state) );
}

/* Element-wise polynomial addition and subtraction */

static inline void
fd_mlkem_poly_add( fd_mlkem_poly_t *       r,
                   fd_mlkem_poly_t const * a,
                   fd_mlkem_poly_t const * b ) {
  for( ulong i=0UL; i<256UL; i++ ) {
    r->coeff[ i ] = (short)(a->coeff[ i ] + b->coeff[ i ]);
  }
}

static inline void
fd_mlkem_poly_sub( fd_mlkem_poly_t *       r,
                   fd_mlkem_poly_t const * a,
                   fd_mlkem_poly_t const * b ) {
  for( ulong i=0UL; i<256UL; i++ ) {
    r->coeff[ i ] = (short)(a->coeff[ i ] - b->coeff[ i ]);
  }
}

/* Check that all 256 coefficients of p are in [0, 3328].
   Returns 0 if all coefficients are valid, non-zero otherwise. */

static inline uint
fd_mlkem_poly_check_mod_q( fd_mlkem_poly_t const * p ) {
  uint bad = 0U;
  for( ulong i=0UL; i<256UL; i++ ) {
    bad |= (uint)( (ushort)p->coeff[ i ] >= (ushort)FD_MLKEM_Q );
  }
  FD_COMPILER_FORGET( bad );
  return bad;
}

/* Constant-time Compress_d(x) and Decompress_d(y) (FIPS 203 Eqs. 4.7, 4.8).
   For x in [0, 3328] and d in {1, 4, 10},
     floor( ((x << d) + 1664) / 3329 ) == (((x << d) + 1664) * 20642679) >> 36
   is exact for all inputs. */

static inline uint
fd_mlkem_compress_d( short x,
                     uint  d ) {
  ulong num = ((ulong)(ushort)x << d) + 1664UL;
  return (uint)((num * 20642679UL) >> 36) & ((1U << d) - 1U);
}

static inline short
fd_mlkem_decompress_d( uint y,
                       uint d ) {
  return (short)((3329U * y + (1U << (d - 1U))) >> d);
}

/* Message encoding/decoding (d = 1) */

static inline void FD_FN_SENSITIVE
fd_mlkem_poly_to_msg( uchar                   msg[ 32 ],
                      fd_mlkem_poly_t const * a ) {
  for( ulong i=0UL; i<32UL; i++ ) {
    uint byte = 0U;
    for( ulong j=0UL; j<8UL; j++ ) {
      byte |= fd_mlkem_compress_d( a->coeff[ 8UL*i + j ], 1U ) << j;
    }
    msg[ i ] = (uchar)byte;
  }
}

static inline void FD_FN_SENSITIVE
fd_mlkem_poly_from_msg( fd_mlkem_poly_t * r,
                        uchar const       msg[ 32 ] ) {
  for( ulong i=0UL; i<32UL; i++ ) {
    uint byte = (uint)msg[ i ];
    for( ulong j=0UL; j<8UL; j++ ) {
      uint bit = (byte >> j) & 1U;
      FD_COMPILER_FORGET( bit );
      short mask = (short)-(short)bit;
      r->coeff[ 8UL*i + j ] = (short)(mask & (short)1665);
    }
  }
}

/* Ciphertext compression/decompression for d in {4, 10} */

static inline void
fd_mlkem_poly_compress_d4( uchar                   out[ 128 ],
                           fd_mlkem_poly_t const * a ) {
  for( ulong i=0UL; i<128UL; i++ ) {
    uint t0 = fd_mlkem_compress_d( a->coeff[ 2UL*i       ], 4U );
    uint t1 = fd_mlkem_compress_d( a->coeff[ 2UL*i + 1UL ], 4U );
    out[ i ] = (uchar)(t0 | (t1 << 4));
  }
}

static inline void
fd_mlkem_poly_decompress_d4( fd_mlkem_poly_t * r,
                             uchar const       in[ 128 ] ) {
  for( ulong i=0UL; i<128UL; i++ ) {
    uint b = (uint)in[ i ];
    r->coeff[ 2UL*i       ] = fd_mlkem_decompress_d( b & 15U, 4U );
    r->coeff[ 2UL*i + 1UL ] = fd_mlkem_decompress_d( b >> 4,  4U );
  }
}

static inline void
fd_mlkem_poly_compress_d10( uchar                   out[ 320 ],
                            fd_mlkem_poly_t const * a ) {
  for( ulong i=0UL; i<64UL; i++ ) {
    ulong v = (ulong)fd_mlkem_compress_d( a->coeff[ 4UL*i       ], 10U )
            | ((ulong)fd_mlkem_compress_d( a->coeff[ 4UL*i + 1UL ], 10U ) << 10)
            | ((ulong)fd_mlkem_compress_d( a->coeff[ 4UL*i + 2UL ], 10U ) << 20)
            | ((ulong)fd_mlkem_compress_d( a->coeff[ 4UL*i + 3UL ], 10U ) << 30);
    out[ 5UL*i       ] = (uchar)(v      );
    out[ 5UL*i + 1UL ] = (uchar)(v >>  8);
    out[ 5UL*i + 2UL ] = (uchar)(v >> 16);
    out[ 5UL*i + 3UL ] = (uchar)(v >> 24);
    out[ 5UL*i + 4UL ] = (uchar)(v >> 32);
  }
}

static inline void
fd_mlkem_poly_decompress_d10( fd_mlkem_poly_t * r,
                              uchar const       in[ 320 ] ) {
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
}

#endif /* HEADER_fd_src_ballet_mlkem_fd_mlkem_private_h */

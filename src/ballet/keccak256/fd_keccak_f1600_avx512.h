#ifndef HEADER_fd_src_ballet_keccak256_fd_keccak_f1600_avx512_h
#define HEADER_fd_src_ballet_keccak256_fd_keccak_f1600_avx512_h

/* Zero-spill 32-register AVX-512 Keccak-f[1600] permutations
   (implemented in fd_keccak_f1600_avx512.S) and multi-lane extraction
   and 1-way SHAKE/SHA-3 helpers.  Shared across AVX-512 post-quantum
   ballet implementations (fd_mlkem, fd_mldsa, etc.). */

#include "fd_shake_private.h"
#include "../../util/simd/fd_sse.h"
#include "../../util/simd/fd_avx.h"
#include "../../util/simd/fd_avx512.h"

FD_PROTOTYPES_BEGIN

void fd_keccak_f1600_x8( wwv_t state[ 25 ] );
void fd_keccak_f1600_x4( wv_t  state[ 25 ] );
void fd_keccak_f1600_x2( vv_t  state[ 25 ] );
void fd_keccak_f1600_x1( ulong state[ 25 ] );

/* Extract a 168-byte SHAKE128 block (21 u64 lanes) for instances
   [lane_start, lane_end) from an 8-way state[0..20] into
   out_base + lane*out_stride + off. */

static inline void
fd_keccak_x8_extract_168( uchar *       out_base,
                          ulong         out_stride,
                          ulong         off,
                          wwv_t const   state[ 25 ],
                          ulong         lane_start,
                          ulong         lane_end ) {
  wwv_t b[ 8 ];
  wwv_t z = wwv_zero();

  wwv_transpose_8x8( state[  0 ], state[  1 ], state[  2 ], state[  3 ],
                     state[  4 ], state[  5 ], state[  6 ], state[  7 ],
                     b[ 0 ], b[ 1 ], b[ 2 ], b[ 3 ],
                     b[ 4 ], b[ 5 ], b[ 6 ], b[ 7 ] );
  for( ulong l=lane_start; l<lane_end; l++ ) {
    wwv_stu( out_base + l * out_stride + off + 0UL, b[ l ] );
  }

  wwv_transpose_8x8( state[  8 ], state[  9 ], state[ 10 ], state[ 11 ],
                     state[ 12 ], state[ 13 ], state[ 14 ], state[ 15 ],
                     b[ 0 ], b[ 1 ], b[ 2 ], b[ 3 ],
                     b[ 4 ], b[ 5 ], b[ 6 ], b[ 7 ] );
  for( ulong l=lane_start; l<lane_end; l++ ) {
    wwv_stu( out_base + l * out_stride + off + 64UL, b[ l ] );
  }

  wwv_transpose_8x8( state[ 16 ], state[ 17 ], state[ 18 ], state[ 19 ],
                     state[ 20 ], z,           z,           z,
                     b[ 0 ], b[ 1 ], b[ 2 ], b[ 3 ],
                     b[ 4 ], b[ 5 ], b[ 6 ], b[ 7 ] );
  for( ulong l=lane_start; l<lane_end; l++ ) {
    wwv_stu_if( 0x1F, out_base + l * out_stride + off + 128UL, b[ l ] );
  }
}

/* Extract a 136-byte SHAKE256 block (17 u64 lanes) for instances
   [lane_start, lane_end) from an 8-way state[0..16] into
   out_base + lane*out_stride + off. */

static inline void
fd_keccak_x8_extract_136( uchar *       out_base,
                          ulong         out_stride,
                          ulong         off,
                          wwv_t const   state[ 25 ],
                          ulong         lane_start,
                          ulong         lane_end ) {
  wwv_t b[ 8 ];

  wwv_transpose_8x8( state[  0 ], state[  1 ], state[  2 ], state[  3 ],
                     state[  4 ], state[  5 ], state[  6 ], state[  7 ],
                     b[ 0 ], b[ 1 ], b[ 2 ], b[ 3 ],
                     b[ 4 ], b[ 5 ], b[ 6 ], b[ 7 ] );
  for( ulong l=lane_start; l<lane_end; l++ ) {
    wwv_stu( out_base + l * out_stride + off + 0UL, b[ l ] );
  }

  wwv_transpose_8x8( state[  8 ], state[  9 ], state[ 10 ], state[ 11 ],
                     state[ 12 ], state[ 13 ], state[ 14 ], state[ 15 ],
                     b[ 0 ], b[ 1 ], b[ 2 ], b[ 3 ],
                     b[ 4 ], b[ 5 ], b[ 6 ], b[ 7 ] );
  uchar const * s16 = (uchar const *)&state[ 16 ];
  for( ulong l=lane_start; l<lane_end; l++ ) {
    uchar * dst = out_base + l * out_stride + off;
    wwv_stu( dst + 64UL, b[ l ] );
    FD_STORE( ulong, dst + 128UL, FD_LOAD( ulong, s16 + 8UL*l ) );
  }
}

/* Extract 128 bytes (16 u64 lanes) for instances [0..cnt) of
   state[0..15] into out_base + lane*out_stride. */

static inline void
fd_keccak_x8_extract_128( uchar *       out_base,
                          ulong         out_stride,
                          wwv_t const   state[ 25 ],
                          ulong         cnt ) {
  wwv_t b[ 8 ];

  wwv_transpose_8x8( state[  0 ], state[  1 ], state[  2 ], state[  3 ],
                     state[  4 ], state[  5 ], state[  6 ], state[  7 ],
                     b[ 0 ], b[ 1 ], b[ 2 ], b[ 3 ],
                     b[ 4 ], b[ 5 ], b[ 6 ], b[ 7 ] );
  for( ulong l=0UL; l<cnt; l++ ) {
    wwv_stu( out_base + l * out_stride + 0UL, b[ l ] );
  }

  wwv_transpose_8x8( state[  8 ], state[  9 ], state[ 10 ], state[ 11 ],
                     state[ 12 ], state[ 13 ], state[ 14 ], state[ 15 ],
                     b[ 0 ], b[ 1 ], b[ 2 ], b[ 3 ],
                     b[ 4 ], b[ 5 ], b[ 6 ], b[ 7 ] );
  for( ulong l=0UL; l<cnt; l++ ) {
    wwv_stu( out_base + l * out_stride + 64UL, b[ l ] );
  }
}

/* Extract 32 bytes (4 u64 lanes) for instances [lane_start, lane_end)
   of state[0..3] into out_base + lane*out_stride + off. */

static inline void
fd_keccak_x8_extract_32( uchar *       out_base,
                         ulong         out_stride,
                         ulong         off,
                         wwv_t const   state[ 25 ],
                         ulong         lane_start,
                         ulong         lane_end ) {
  wwv_t b0[ 8 ];
  wwv_t z = wwv_zero();

  wwv_transpose_8x8( state[ 0 ], state[ 1 ], state[ 2 ], state[ 3 ],
                     z,          z,          z,          z,
                     b0[ 0 ], b0[ 1 ], b0[ 2 ], b0[ 3 ],
                     b0[ 4 ], b0[ 5 ], b0[ 6 ], b0[ 7 ] );

  for( ulong l=lane_start; l<lane_end; l++ ) {
    wwv_stu_if( 0x0F, out_base + l * out_stride + off, b0[ l ] );
  }
}

/* Extract all 25 u64 lanes of a single instance `lane` (0..7) from an
   8-way state into scalar state_out[25]. */

static inline void
fd_keccak_x8_extract_state( ulong       state_out[ 25 ],
                            wwv_t const state[ 25 ],
                            ulong       lane ) {
  uchar const * p = (uchar const *)state;
  for( ulong i=0UL; i<25UL; i++ ) {
    state_out[ i ] = FD_LOAD( ulong, p + 64UL*i + 8UL*lane );
  }
}

/* Extract all 25 u64 lanes of a single instance `lane` (0..3) from a
   4-way state into scalar state_out[25]. */

static inline void
fd_keccak_x4_extract_state( ulong      state_out[ 25 ],
                            wv_t const state[ 25 ],
                            ulong      lane ) {
  uchar const * p = (uchar const *)state;
  for( ulong i=0UL; i<25UL; i++ ) {
    state_out[ i ] = FD_LOAD( ulong, p + 32UL*i + 8UL*lane );
  }
}

/* Extract 168 bytes (21 u64 lanes) for a single lane of a 4-way state
   into dst[168]. */

static inline void
fd_keccak_x4_extract_168_lane( uchar      dst[ 168 ],
                               wv_t const state[ 25 ],
                               ulong      lane ) {
  uchar const * p = (uchar const *)state;
  for( ulong i=0UL; i<21UL; i++ ) {
    FD_STORE( ulong, dst + 8UL*i, FD_LOAD( ulong, p + 32UL*i + 8UL*lane ) );
  }
}

/* Extract 168 bytes (21 u64 lanes) for Lanes 0, 1, 2 of a 4-way state
   into dst0, dst1, dst2 using 4x4 AVX2 transposes (eliminates 32B->8B
   store-to-load forwarding stalls!). */

static inline void
fd_keccak_x4_extract_168_lo3( uchar      dst0[ 168 ],
                              uchar      dst1[ 168 ],
                              uchar      dst2[ 168 ],
                              wv_t const state[ 25 ] ) {
  for( ulong grp=0UL; grp<5UL; grp++ ) {
    wv_t r0 = state[ 4UL*grp + 0UL ];
    wv_t r1 = state[ 4UL*grp + 1UL ];
    wv_t r2 = state[ 4UL*grp + 2UL ];
    wv_t r3 = state[ 4UL*grp + 3UL ];
    wv_t t0 = _mm256_unpacklo_epi64( r0, r1 );
    wv_t t1 = _mm256_unpackhi_epi64( r0, r1 );
    wv_t t2 = _mm256_unpacklo_epi64( r2, r3 );
    wv_t t3 = _mm256_unpackhi_epi64( r2, r3 );
    wv_stu( dst0 + 32UL*grp, _mm256_permute2x128_si256( t0, t2, 0x20 ) );
    wv_stu( dst1 + 32UL*grp, _mm256_permute2x128_si256( t1, t3, 0x20 ) );
    wv_stu( dst2 + 32UL*grp, _mm256_permute2x128_si256( t0, t2, 0x31 ) );
  }
  uchar const * s20 = (uchar const *)&state[ 20 ];
  FD_STORE( ulong, dst0 + 160UL, FD_LOAD( ulong, s20 +  0UL ) );
  FD_STORE( ulong, dst1 + 160UL, FD_LOAD( ulong, s20 +  8UL ) );
  FD_STORE( ulong, dst2 + 160UL, FD_LOAD( ulong, s20 + 16UL ) );
}

/* Extract a 136-byte SHAKE256 block (17 u64 lanes) for all 4 instances
   of a 4-way state into out_base + lane*out_stride + off using 4x4
   AVX2 transposes. */

static inline void
fd_keccak_x4_extract_136( uchar *    out_base,
                          ulong      out_stride,
                          ulong      off,
                          wv_t const state[ 25 ] ) {
  for( ulong grp=0UL; grp<4UL; grp++ ) {
    wv_t r0 = state[ 4UL*grp + 0UL ];
    wv_t r1 = state[ 4UL*grp + 1UL ];
    wv_t r2 = state[ 4UL*grp + 2UL ];
    wv_t r3 = state[ 4UL*grp + 3UL ];
    wv_t t0 = _mm256_unpacklo_epi64( r0, r1 );
    wv_t t1 = _mm256_unpackhi_epi64( r0, r1 );
    wv_t t2 = _mm256_unpacklo_epi64( r2, r3 );
    wv_t t3 = _mm256_unpackhi_epi64( r2, r3 );
    wv_t c0 = _mm256_permute2x128_si256( t0, t2, 0x20 );
    wv_t c1 = _mm256_permute2x128_si256( t1, t3, 0x20 );
    wv_t c2 = _mm256_permute2x128_si256( t0, t2, 0x31 );
    wv_t c3 = _mm256_permute2x128_si256( t1, t3, 0x31 );
    wv_stu( out_base + 0UL*out_stride + off + 32UL*grp, c0 );
    wv_stu( out_base + 1UL*out_stride + off + 32UL*grp, c1 );
    wv_stu( out_base + 2UL*out_stride + off + 32UL*grp, c2 );
    wv_stu( out_base + 3UL*out_stride + off + 32UL*grp, c3 );
  }
  uchar const * s16 = (uchar const *)&state[ 16 ];
  for( ulong l=0UL; l<4UL; l++ ) {
    FD_STORE( ulong, out_base + l*out_stride + off + 128UL, FD_LOAD( ulong, s16 + 8UL*l ) );
  }
}

/* Extract 136 bytes (17 u64 lanes) for Lanes 2 & 3 of a 4-way state using
   4x4 AVX2 transposes (avoids 32B->8B store-to-load forwarding stalls!). */

static inline void
fd_keccak_x4_extract_136_hi2( uchar      dst2[ 136 ],
                              uchar      dst3[ 136 ],
                              wv_t const state[ 25 ] ) {
  for( ulong grp=0UL; grp<4UL; grp++ ) {
    wv_t r0 = state[ 4UL*grp + 0UL ];
    wv_t r1 = state[ 4UL*grp + 1UL ];
    wv_t r2 = state[ 4UL*grp + 2UL ];
    wv_t r3 = state[ 4UL*grp + 3UL ];
    wv_t t0 = _mm256_unpacklo_epi64( r0, r1 );
    wv_t t1 = _mm256_unpackhi_epi64( r0, r1 );
    wv_t t2 = _mm256_unpacklo_epi64( r2, r3 );
    wv_t t3 = _mm256_unpackhi_epi64( r2, r3 );
    wv_stu( dst2 + 32UL*grp, _mm256_permute2x128_si256( t0, t2, 0x31 ) );
    wv_stu( dst3 + 32UL*grp, _mm256_permute2x128_si256( t1, t3, 0x31 ) );
  }
  uchar const * s16 = (uchar const *)&state[ 16 ];
  FD_STORE( ulong, dst2 + 128UL, FD_LOAD( ulong, s16 + 16UL ) );
  FD_STORE( ulong, dst3 + 128UL, FD_LOAD( ulong, s16 + 24UL ) );
}

static inline void
fd_keccak_x4_extract_32_hi2( uchar      dst2[ 32 ],
                             uchar      dst3[ 32 ],
                             wv_t const state[ 25 ] ) {
  wv_t t0 = _mm256_unpacklo_epi64( state[ 0 ], state[ 1 ] );
  wv_t t1 = _mm256_unpackhi_epi64( state[ 0 ], state[ 1 ] );
  wv_t t2 = _mm256_unpacklo_epi64( state[ 2 ], state[ 3 ] );
  wv_t t3 = _mm256_unpackhi_epi64( state[ 2 ], state[ 3 ] );
  wv_stu( dst2, _mm256_permute2x128_si256( t0, t2, 0x31 ) );
  wv_stu( dst3, _mm256_permute2x128_si256( t1, t3, 0x31 ) );
}

static inline void
fd_keccak_x4_extract_32_lo2( uchar      dst0[ 32 ],
                             uchar      dst1[ 32 ],
                             wv_t const state[ 25 ] ) {
  wv_t t0 = _mm256_unpacklo_epi64( state[ 0 ], state[ 1 ] );
  wv_t t1 = _mm256_unpackhi_epi64( state[ 0 ], state[ 1 ] );
  wv_t t2 = _mm256_unpacklo_epi64( state[ 2 ], state[ 3 ] );
  wv_t t3 = _mm256_unpackhi_epi64( state[ 2 ], state[ 3 ] );
  wv_stu( dst0, _mm256_permute2x128_si256( t0, t2, 0x20 ) );
  wv_stu( dst1, _mm256_permute2x128_si256( t1, t3, 0x20 ) );
}

static inline void
fd_keccak_x4_extract_32( uchar *    out_base,
                         ulong      out_stride,
                         ulong      off,
                         wv_t const state[ 25 ] ) {
  wv_t r0 = state[ 0 ], r1 = state[ 1 ], r2 = state[ 2 ], r3 = state[ 3 ];
  wv_t t0 = _mm256_unpacklo_epi64( r0, r1 );
  wv_t t1 = _mm256_unpackhi_epi64( r0, r1 );
  wv_t t2 = _mm256_unpacklo_epi64( r2, r3 );
  wv_t t3 = _mm256_unpackhi_epi64( r2, r3 );
  wv_stu( out_base + 0UL*out_stride + off, _mm256_permute2x128_si256( t0, t2, 0x20 ) );
  wv_stu( out_base + 1UL*out_stride + off, _mm256_permute2x128_si256( t1, t3, 0x20 ) );
  wv_stu( out_base + 2UL*out_stride + off, _mm256_permute2x128_si256( t0, t2, 0x31 ) );
  wv_stu( out_base + 3UL*out_stride + off, _mm256_permute2x128_si256( t1, t3, 0x31 ) );
}

/* 1-way AVX-512VL XMM streaming SHAKE sponge built on
   fd_keccak_f1600_x1. */

static inline void FD_FN_SENSITIVE
fd_shake_x1_init( fd_shake_t * s,
                  ulong        rate ) {
  fd_memset( s->state, 0, sizeof(s->state) );
  s->pos  = 0UL;
  s->rate = rate;
}

static inline void FD_FN_SENSITIVE
fd_shake_x1_absorb( fd_shake_t *  s,
                    uchar const * in,
                    ulong         in_sz ) {
  uchar * sb   = (uchar *)s->state;
  ulong   pos  = s->pos;
  ulong   rate = s->rate;

  while( in_sz ) {
    ulong take = fd_ulong_min( in_sz, rate - pos );
    if( pos==0UL && take==rate ) {
      ulong nwords = rate >> 3;
      for( ulong i=0UL; i<nwords; i++ ) {
        s->state[ i ] ^= FD_LOAD( ulong, in + 8UL*i );
      }
      fd_keccak_f1600_x1( s->state );
      in    += rate;
      in_sz -= rate;
    } else {
      for( ulong i=0UL; i<take; i++ ) sb[ pos + i ] ^= in[ i ];
      pos   += take;
      in    += take;
      in_sz -= take;
      if( pos == rate ) {
        fd_keccak_f1600_x1( s->state );
        pos = 0UL;
      }
    }
  }
  s->pos = pos;
}

static inline void FD_FN_SENSITIVE
fd_shake_x1_fini( fd_shake_t * s,
                  uchar        pad_byte ) {
  uchar * sb = (uchar *)s->state;
  sb[ s->pos       ] ^= pad_byte;
  sb[ s->rate - 1UL ] ^= (uchar)0x80;
  fd_keccak_f1600_x1( s->state );
  s->pos = 0UL;
}

static inline void FD_FN_SENSITIVE
fd_shake_x1_squeeze( fd_shake_t * s,
                     uchar *      out,
                     ulong        out_sz ) {
  uchar const * sb   = (uchar const *)s->state;
  ulong         pos  = s->pos;
  ulong         rate = s->rate;

  while( out_sz ) {
    if( pos == rate ) {
      fd_keccak_f1600_x1( s->state );
      pos = 0UL;
    }
    ulong take = fd_ulong_min( out_sz, rate - pos );
    fd_memcpy( out, sb + pos, take );
    out    += take;
    out_sz -= take;
    pos    += take;
  }
  s->pos = pos;
}

static inline void FD_FN_SENSITIVE
fd_shake_x1_zero( fd_shake_t * s ) {
  fd_memzero_explicit( s, sizeof(*s) );
}

FD_PROTOTYPES_END

#endif /* HEADER_fd_src_ballet_keccak256_fd_keccak_f1600_avx512_h */

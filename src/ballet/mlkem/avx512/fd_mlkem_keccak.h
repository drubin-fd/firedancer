#ifndef HEADER_fd_src_ballet_mlkem_avx512_fd_mlkem_keccak_h
#define HEADER_fd_src_ballet_mlkem_avx512_fd_mlkem_keccak_h

#include "../fd_mlkem_private.h"
#include "../../keccak256/fd_keccak_f1600_avx512.h"

/* G(d || k) and G(a || b) using the zero-spill AVX-512VL 1-way XMM
   Keccak-f[1600] permutation. */

static inline void FD_FN_SENSITIVE
fd_mlkem512_g_33( uchar       out[ 64 ],
                  uchar const d  [ 32 ],
                  uchar       k_byte ) {
  ulong state[ 25 ] = {0};
  uchar * sb = (uchar *)state;
  fd_memcpy( sb, d, 32UL );
  sb[ 32 ]                         = k_byte;
  sb[ 33 ]                         = (uchar)0x06;
  sb[ FD_MLKEM_SHA3_512_RATE-1UL ] = (uchar)0x80;
  fd_keccak_f1600_x1( state );
  fd_memcpy( out, sb, 64UL );
  fd_memzero_explicit( state, sizeof(state) );
}

static inline void FD_FN_SENSITIVE
fd_mlkem512_g_64( uchar       out[ 64 ],
                  uchar const a  [ 32 ],
                  uchar const b  [ 32 ] ) {
  ulong state[ 25 ] = {0};
  uchar * sb = (uchar *)state;
  fd_memcpy( sb,        a, 32UL );
  fd_memcpy( sb + 32UL, b, 32UL );
  sb[ 64 ]                         = (uchar)0x06;
  sb[ FD_MLKEM_SHA3_512_RATE-1UL ] = (uchar)0x80;
  fd_keccak_f1600_x1( state );
  fd_memcpy( out, sb, 64UL );
  fd_memzero_explicit( state, sizeof(state) );
}

static inline void
fd_mlkem_x8_extract_168( uchar         out[ 8 ][ 528 ],
                         ulong         off,
                         wwv_t const   state[ 25 ],
                         ulong         lane_start,
                         ulong         lane_end ) {
  fd_keccak_x8_extract_168( &out[ 0 ][ 0 ], 528UL, off, state, lane_start, lane_end );
}

static inline void FD_FN_SENSITIVE
fd_mlkem_x8_extract_128( uchar       out[ 8 ][ 128 ],
                         wwv_t const state[ 25 ],
                         ulong       cnt ) {
  fd_keccak_x8_extract_128( &out[ 0 ][ 0 ], 128UL, state, cnt );
}

/* Fused 2-way XMM Keccak-f[1600] finishing blocks 2..8 of:
     h     = SHA3-256( ek[ 1184 ] )                 (rate 136, suffix 0x06)
     k_bar = SHAKE256( z[ 32 ] || ct[ 1088 ], 32 )  (rate 136, suffix 0x1F)
   starting from `st` which has already processed blocks 0 and 1. */

static inline void FD_FN_SENSITIVE
fd_mlkem_h_and_j_x2_finish( uchar       h    [ 32 ],
                            uchar       k_bar[ 32 ],
                            vv_t        st   [ 25 ],
                            uchar const ek   [ FD_MLKEM768_EK_SZ ],
                            uchar const ct   [ FD_MLKEM768_CT_SZ ] ) {
  /* Blocks 2..7: ek[136*blk .. 136*blk+135] and ct[136*blk-32 .. 136*blk+103] */
  for( ulong blk=2UL; blk<8UL; blk++ ) {
    uchar const * pa = ek + blk * 136UL;
    uchar const * pb = ct + blk * 136UL - 32UL;
    for( ulong i=0UL; i<17UL; i++ ) {
      ulong a = FD_LOAD( ulong, pa + 8UL*i );
      ulong b = FD_LOAD( ulong, pb + 8UL*i );
      st[ i ] = vv_xor( st[ i ], vv( a, b ) );
    }
    fd_keccak_f1600_x2( st );
  }

  /* Block 8 (final padded block):
     ek remaining: 1184 - 8*136 = 96 bytes (12 u64s), pad 0x06 at byte 96, 0x80 at byte 135.
     z||ct remaining: 1120 - 8*136 = 32 bytes (4 u64s), pad 0x1F at byte 32, 0x80 at byte 135. */
  uchar const * pa = ek + 8UL * 136UL;
  uchar const * pb = ct + 8UL * 136UL - 32UL;
  for( ulong i=0UL; i<4UL; i++ ) {
    ulong a = FD_LOAD( ulong, pa + 8UL*i );
    ulong b = FD_LOAD( ulong, pb + 8UL*i );
    st[ i ] = vv_xor( st[ i ], vv( a, b ) );
  }
  st[ 4 ] = vv_xor( st[ 4 ], vv( FD_LOAD( ulong, pa + 32UL ), 0x1FUL ) );
  for( ulong i=5UL; i<12UL; i++ ) {
    ulong a = FD_LOAD( ulong, pa + 8UL*i );
    st[ i ] = vv_xor( st[ i ], vv( a, 0UL ) );
  }
  st[ 12 ] = vv_xor( st[ 12 ], vv( 0x06UL, 0UL ) );
  st[ 16 ] = vv_xor( st[ 16 ], vv_bcast( 0x8000000000000000UL ) );

  fd_keccak_f1600_x2( st );

  for( ulong i=0UL; i<4UL; i++ ) {
    FD_STORE( ulong, h     + 8UL*i, vv_extract( st[ i ], 0 ) );
    FD_STORE( ulong, k_bar + 8UL*i, vv_extract( st[ i ], 1 ) );
  }
}

#endif /* HEADER_fd_src_ballet_mlkem_avx512_fd_mlkem_keccak_h */

#include "../fd_mldsa_private.h"
#include "../../keccak256/fd_keccak_f1600_avx512.h"
#include "fd_mldsa_poly.h"

/* Finish RejNTTPoly from an initial 5-block (840-byte) SHAKE128 squeeze
   and permute directly into permuted NTT order. */

static inline void
fd_mldsa512_finish_rej_ntt_x8( fd_mldsa_poly_t * r,
                               uchar const       buf[ 840 ],
                               wwv_t const       x8_st[ 25 ],
                               ulong             lane ) {
  ulong b = fd_mldsa512_rej_ntt_perm_fast( r, buf );
  if( FD_LIKELY( b == 8UL ) ) return;

  int tmp[ 272 ] WW_ATTR;
  ulong target = 256UL - 32UL*b;
  ulong ctr = fd_mldsa512_rej_ntt_buf( tmp, 0UL, target, buf + 96UL*b, 840UL - 96UL*b );
  if( FD_UNLIKELY( ctr < target ) ) {
    ulong st[ 25 ];
    fd_keccak_x8_extract_state( st, x8_st, lane );
    while( ctr < target ) {
      fd_keccak_f1600_x1( st );
      ctr = fd_mldsa512_rej_ntt_buf( tmp, ctr, target, (uchar const *)st, 168UL );
    }
  }
  fd_mldsa512_perm_store_tail( r, tmp, b );
}

static inline void
fd_mldsa512_finish_rej_ntt_x4( fd_mldsa_poly_t * r,
                               uchar const       buf[ 840 ],
                               wv_t const        x4_st[ 25 ],
                               ulong             lane ) {
  ulong b = fd_mldsa512_rej_ntt_perm_fast( r, buf );
  if( FD_LIKELY( b == 8UL ) ) return;

  int tmp[ 272 ] WW_ATTR;
  ulong target = 256UL - 32UL*b;
  ulong ctr = fd_mldsa512_rej_ntt_buf( tmp, 0UL, target, buf + 96UL*b, 840UL - 96UL*b );
  if( FD_UNLIKELY( ctr < target ) ) {
    ulong st[ 25 ];
    fd_keccak_x4_extract_state( st, x4_st, lane );
    while( ctr < target ) {
      fd_keccak_f1600_x1( st );
      ctr = fd_mldsa512_rej_ntt_buf( tmp, ctr, target, (uchar const *)st, 168UL );
    }
  }
  fd_mldsa512_perm_store_tail( r, tmp, b );
}

/* Finish RejBoundedPoly (eta = 2) from an initial 2-block (272-byte)
   SHAKE256 squeeze, continuing with 1-way XMM Keccak if needed. */

static inline void FD_FN_SENSITIVE
fd_mldsa512_finish_rej_bounded_x8( fd_mldsa_poly_t * r,
                                   uchar const       buf[ 272 ],
                                   wwv_t const       x8_st[ 25 ],
                                   ulong             lane ) {
  int tmp[ 272 ] WW_ATTR;
  ulong ctr = fd_mldsa512_rej_bounded_eta2_buf( tmp, 0UL, buf, 272UL );
  if( FD_UNLIKELY( ctr < 256UL ) ) {
    ulong st[ 25 ];
    fd_keccak_x8_extract_state( st, x8_st, lane );
    while( ctr < 256UL ) {
      fd_keccak_f1600_x1( st );
      ctr = fd_mldsa512_rej_bounded_eta2_buf( tmp, ctr, (uchar const *)st, 136UL );
    }
    fd_memzero_explicit( st, sizeof(st) );
  }
  fd_memcpy( r->coeff, tmp, 256UL * sizeof(int) );
  fd_memzero_explicit( tmp, sizeof(tmp) );
}

/* Expand 2 rows (8 polynomials) of matrix A_hat in a single 8-way
   AVX-512 SHAKE128 batch (5 x8 Keccak calls). */

static inline void
fd_mldsa512_expand_a_rows2( fd_mldsa_poly_t (*out)[ FD_MLDSA44_L ],
                            uchar const     rho[ 32 ],
                            ulong           row_base ) {
  wwv_t st[ 25 ];
  wwv_t z = wwv_zero();
  for( ulong i=0UL; i<4UL; i++ ) {
    st[ i ] = wwv_bcast( FD_LOAD( ulong, rho + 8UL*i ) );
  }
  ulong r0 = row_base << 8;
  ulong r1 = (row_base + 1UL) << 8;
  st[ 4 ] = wwv( 0x1F0000UL | r0 | 0UL, 0x1F0000UL | r0 | 1UL,
                 0x1F0000UL | r0 | 2UL, 0x1F0000UL | r0 | 3UL,
                 0x1F0000UL | r1 | 0UL, 0x1F0000UL | r1 | 1UL,
                 0x1F0000UL | r1 | 2UL, 0x1F0000UL | r1 | 3UL );
  for( ulong i=5UL; i<25UL; i++ ) st[ i ] = z;
  st[ 20 ] = wwv_bcast( 0x8000000000000000UL );

  uchar buf[ 8 ][ 896 ] WW_ATTR;
  for( ulong blk=0UL; blk<5UL; blk++ ) {
    fd_keccak_f1600_x8( st );
    fd_keccak_x8_extract_168( &buf[ 0 ][ 0 ], 896UL, 168UL*blk, st, 0UL, 8UL );
  }

  for( ulong lane=0UL; lane<8UL; lane++ ) {
    fd_mldsa512_finish_rej_ntt_x8( &out[ lane >> 2 ][ lane & 3UL ], buf[ lane ], st, lane );
  }
}

/* SampleInBall(c_tilde) directly into sparse +/-1 position lists
   (p_pos[0..n_pos), p_neg[0..n_neg)) for Sign's zero-NTT PSPM-TEE. */

static inline void
fd_mldsa512_sample_in_ball_sparse( uchar       p_pos[ FD_MLDSA44_TAU ],
                                   ulong *     n_pos_out,
                                   uchar       p_neg[ FD_MLDSA44_TAU ],
                                   ulong *     n_neg_out,
                                   ulong       st[ 25 ] ) {
  uchar const * sb = (uchar const *)st;
  ulong signs = st[ 0 ];
  ulong pos   = 8UL;

  schar c[ 256 ] WW_ATTR;
  fd_memset( c, 0, sizeof(c) );
  uchar all_pos[ FD_MLDSA44_TAU ];

  /* Invariant: before step i, c[i] == 0.
     If c[j] == 0, j becomes newly non-zero; if c[j] != 0, j was already
     recorded and i becomes newly non-zero. Thus all_pos[0..38] holds the
     exact 39 non-zero positions with zero 256-byte scan! */
  for( ulong i=256UL - FD_MLDSA44_TAU, k=0UL; i<256UL; i++, k++ ) {
    uchar j;
    do {
      if( FD_UNLIKELY( pos == FD_SHAKE256_RATE ) ) {
        fd_keccak_f1600_x1( st );
        pos = 0UL;
      }
      j = sb[ pos++ ];
    } while( (ulong)j > i );
    schar prev = c[ j ];
    all_pos[ k ] = prev ? (uchar)i : j;
    c[ i ] = prev;
    c[ j ] = (schar)(1 - 2 * (int)(signs & 1UL));
    signs >>= 1;
  }

  /* Branchless split into p_pos[] and p_neg[] (zero mispredicts!) */
  ulong np = 0UL, nn = 0UL;
  for( ulong k=0UL; k<FD_MLDSA44_TAU; k++ ) {
    uchar p = all_pos[ k ];
    schar v = c[ p ];
    p_pos[ np ] = p; np += (ulong)(v > 0);
    p_neg[ nn ] = p; nn += (ulong)(v < 0);
  }
  *n_pos_out = np;
  *n_neg_out = nn;
}

/* SampleInBall(c_tilde) from an already-squeezed initial 136-byte
   SHAKE256 state `st[25]` (after the first permutation), squeezing
   additional 1-way blocks only in the rare case that > 128 bytes are
   needed for 39 positions. */

static inline void
fd_mldsa512_sample_in_ball_from_state( fd_mldsa_poly_t * c,
                                       ulong             st[ 25 ] ) {
  uchar const * sb = (uchar const *)st;
  ulong signs = st[ 0 ];
  ulong pos   = 8UL;

  fd_memset( c, 0, sizeof(*c) );
  for( ulong i=256UL - FD_MLDSA44_TAU; i<256UL; i++ ) {
    uchar j;
    do {
      if( FD_UNLIKELY( pos == FD_SHAKE256_RATE ) ) {
        fd_keccak_f1600_x1( st );
        pos = 0UL;
      }
      j = sb[ pos++ ];
    } while( (ulong)j > i );
    c->coeff[ i ] = c->coeff[ j ];
    c->coeff[ j ] = 1 - 2 * (int)(signs & 1UL);
    signs >>= 1;
  }
}

/* Fast 4-way SHAKE256 for 2-way speculative signing with FREE-LANE
   EXPANDMASK PIPELINING (8 x4 = exact same 4,336 cyc as 8 x2 on Zen 4!):
     - Lane 0: c_tilde[0] = H(mu || w1_b0) (perms 0..6) -> ball_st[0] (perm 7)
     - Lane 1: c_tilde[1] = H(mu || w1_b1) (perms 0..6) -> ball_st[1] (perm 7)
     - Lane 2 (FREE): next y[0] (perms 0..4, 576B COMPLETE!) -> next y[2] (perms 5..7, 408B + state)
     - Lane 3 (FREE): next y[1] (perms 0..4, 576B COMPLETE!) -> next y[3] (perms 5..7, 408B + state) */

static inline void
fd_mldsa512_hash_mu_w1_ball_prefetch_x4( uchar       c_tilde [ 2 ][ FD_MLDSA44_CTILDE_SZ ],
                                         ulong       ball_st [ 2 ][ 25 ],
                                         uchar       y_next  [ 4 ][ 576 ],
                                         ulong       y23_st  [ 2 ][ 25 ],
                                         uchar const mu      [ 64 ],
                                         uchar const w1_b0   [ FD_MLDSA44_K * FD_MLDSA44_POLYW1_PACKED_SZ ],
                                         uchar const w1_b1   [ FD_MLDSA44_K * FD_MLDSA44_POLYW1_PACKED_SZ ],
                                         ulong const rpp_w   [ 8 ],
                                         ushort      kappa_next ) {
  ulong const hi80 = 0x8000000000000000UL;
  wv_t st[ 25 ];
  wv_t z = wv_zero();

  /* Perm 0: H Block 0 in Lanes 0..1, next y[0..1] Block 0 in Lanes 2..3 */
  for( ulong i=0UL; i<8UL; i++ ) {
    ulong mv = FD_LOAD( ulong, mu + 8UL*i );
    st[ i ] = wv( mv, mv, rpp_w[ i ], rpp_w[ i ] );
  }
  st[ 8 ] = wv( FD_LOAD( ulong, w1_b0 + 0UL ), FD_LOAD( ulong, w1_b1 + 0UL ),
                0x1F0000UL | (ulong)(ushort)(kappa_next + 0U),
                0x1F0000UL | (ulong)(ushort)(kappa_next + 1U) );
  for( ulong i=1UL; i<9UL; i++ ) {
    st[ i + 8UL ] = wv( FD_LOAD( ulong, w1_b0 + 8UL*i ), FD_LOAD( ulong, w1_b1 + 8UL*i ), 0UL, 0UL );
  }
  st[ 16 ] = wv( FD_LOAD( ulong, w1_b0 + 64UL ), FD_LOAD( ulong, w1_b1 + 64UL ), hi80, hi80 );
  for( ulong i=17UL; i<25UL; i++ ) st[ i ] = z;
  fd_keccak_f1600_x4( st );
  fd_keccak_x4_extract_136_hi2( y_next[ 0 ] + 0UL, y_next[ 1 ] + 0UL, st );

  /* Perms 1..4: H Blocks 1..4 in Lanes 0..1, next y[0..1] Blocks 1..4 in Lanes 2..3 */
  for( ulong blk=0UL; blk<4UL; blk++ ) {
    uchar const * p0 = w1_b0 + 72UL + 136UL*blk;
    uchar const * p1 = w1_b1 + 72UL + 136UL*blk;
    for( ulong i=0UL; i<17UL; i++ ) {
      st[ i ] = wv_xor( st[ i ], wv( FD_LOAD( ulong, p0 + 8UL*i ), FD_LOAD( ulong, p1 + 8UL*i ), 0UL, 0UL ) );
    }
    fd_keccak_f1600_x4( st );
    if( blk < 3UL ) {
      fd_keccak_x4_extract_136_hi2( y_next[ 0 ] + 136UL*(blk + 1UL), y_next[ 1 ] + 136UL*(blk + 1UL), st );
    } else {
      fd_keccak_x4_extract_32_hi2 ( y_next[ 0 ] + 544UL, y_next[ 1 ] + 544UL, st );
    }
  }

  /* Perm 5: H Block 5 in Lanes 0..1; reset Lanes 2..3 to next y[2..3] Block 0! */
  {
    uchar const * p0 = w1_b0 + 72UL + 136UL*4UL;
    uchar const * p1 = w1_b1 + 72UL + 136UL*4UL;
    for( ulong i=0UL; i<8UL; i++ ) {
      wv_t hxor = wv_xor( st[ i ], wv( FD_LOAD( ulong, p0 + 8UL*i ), FD_LOAD( ulong, p1 + 8UL*i ), 0UL, 0UL ) );
      st[ i ] = _mm256_mask_blend_epi64( 0xCU, hxor, _mm256_set1_epi64x( (long long)rpp_w[ i ] ) );
    }
    {
      wv_t hxor = wv_xor( st[ 8 ], wv( FD_LOAD( ulong, p0 + 64UL ), FD_LOAD( ulong, p1 + 64UL ), 0UL, 0UL ) );
      wv_t k23  = wv( 0UL, 0UL, 0x1F0000UL | (ulong)(ushort)(kappa_next + 2U), 0x1F0000UL | (ulong)(ushort)(kappa_next + 3U) );
      st[ 8 ] = _mm256_mask_blend_epi64( 0xCU, hxor, k23 );
    }
    for( ulong i=9UL; i<16UL; i++ ) {
      wv_t hxor = wv_xor( st[ i ], wv( FD_LOAD( ulong, p0 + 8UL*i ), FD_LOAD( ulong, p1 + 8UL*i ), 0UL, 0UL ) );
      st[ i ] = _mm256_mask_blend_epi64( 0xCU, hxor, z );
    }
    {
      wv_t hxor = wv_xor( st[ 16 ], wv( FD_LOAD( ulong, p0 + 128UL ), FD_LOAD( ulong, p1 + 128UL ), 0UL, 0UL ) );
      st[ 16 ] = _mm256_mask_blend_epi64( 0xCU, hxor, _mm256_set1_epi64x( (long long)hi80 ) );
    }
    for( ulong i=17UL; i<25UL; i++ ) st[ i ] = _mm256_mask_blend_epi64( 0xCU, st[ i ], z );
    fd_keccak_f1600_x4( st );
    fd_keccak_x4_extract_136_hi2( y_next[ 2 ] + 0UL, y_next[ 3 ] + 0UL, st );
  }

  /* Perm 6: H Block 6 (final) in Lanes 0..1; next y[2..3] Block 1 in Lanes 2..3 */
  st[  0 ] = wv_xor( st[  0 ], wv( FD_LOAD( ulong, w1_b0 + 752UL ), FD_LOAD( ulong, w1_b1 + 752UL ), 0UL, 0UL ) );
  st[  1 ] = wv_xor( st[  1 ], wv( FD_LOAD( ulong, w1_b0 + 760UL ), FD_LOAD( ulong, w1_b1 + 760UL ), 0UL, 0UL ) );
  st[  2 ] = wv_xor( st[  2 ], wv( 0x1FUL, 0x1FUL, 0UL, 0UL ) );
  st[ 16 ] = wv_xor( st[ 16 ], wv( hi80,   hi80,   0UL, 0UL ) );
  fd_keccak_f1600_x4( st );
  fd_keccak_x4_extract_136_hi2( y_next[ 2 ] + 136UL, y_next[ 3 ] + 136UL, st );

  /* Extract c_tilde[0..1], then Perm 7: SampleInBall in Lanes 0..1 + next y[2..3] Block 2 in Lanes 2..3 */
  fd_keccak_x4_extract_32_lo2( c_tilde[ 0 ], c_tilde[ 1 ], st );
  /* Lanes 0..1 already hold c_tilde[0..1] in st[0..3]! Just reset st[4..24] for Lanes 0..1! */
  st[ 4 ] = _mm256_mask_blend_epi64( 0x3U, st[ 4 ], _mm256_set1_epi64x( 0x1FLL ) );
  for( ulong i=5UL; i<16UL; i++ )  st[ i ] = _mm256_mask_blend_epi64( 0x3U, st[ i ], z );
  st[ 16 ] = _mm256_mask_blend_epi64( 0x3U, st[ 16 ], _mm256_set1_epi64x( (long long)hi80 ) );
  for( ulong i=17UL; i<25UL; i++ ) st[ i ] = _mm256_mask_blend_epi64( 0x3U, st[ i ], z );
  fd_keccak_f1600_x4( st );

  fd_keccak_x4_extract_state( ball_st[ 0 ], st, 0UL );
  fd_keccak_x4_extract_state( ball_st[ 1 ], st, 1UL );
  fd_keccak_x4_extract_136_hi2( y_next[ 2 ] + 272UL, y_next[ 3 ] + 272UL, st );
  fd_keccak_x4_extract_state( y23_st[ 0 ], st, 2UL );
  fd_keccak_x4_extract_state( y23_st[ 1 ], st, 3UL );
}

/* FIPS 204 Algorithm 6: ML-DSA.KeyGen_internal(xi) */

void FD_FN_SENSITIVE
fd_mldsa44_keygen( uchar       pk  [ FD_MLDSA44_PK_SZ ],
                   uchar       sk  [ FD_MLDSA44_SK_SZ ],
                   uchar const seed[ FD_MLDSA44_SEED_SZ ] ) {
  /* (rho, rho', K) = SHAKE256(xi || 4 || 4, 128) — single x1 perm */
  ulong st1[ 25 ] = {0};
  uchar * sb1 = (uchar *)st1;
  fd_memcpy( sb1, seed, 32UL );
  sb1[ 32 ] = (uchar)FD_MLDSA44_K;
  sb1[ 33 ] = (uchar)FD_MLDSA44_L;
  sb1[ 34 ] = FD_SHAKE_PAD_BYTE;
  sb1[ FD_SHAKE256_RATE - 1UL ] = (uchar)0x80;
  fd_keccak_f1600_x1( st1 );

  uchar expanded[ 128 ];
  fd_memcpy( expanded, sb1, 128UL );
  uchar const * rho       = expanded;
  uchar const * rho_prime = expanded + 32UL;
  uchar const * key_k     = expanded + 96UL;

  /* ExpandS: all 8 polynomials (s1[0..3], s2[0..3]) in one 8-way SHAKE256 batch */
  wwv_t st_s[ 25 ];
  wwv_t z = wwv_zero();
  for( ulong i=0UL; i<8UL; i++ ) {
    st_s[ i ] = wwv_bcast( FD_LOAD( ulong, rho_prime + 8UL*i ) );
  }
  st_s[ 8 ] = wwv( 0x1F0000UL, 0x1F0001UL, 0x1F0002UL, 0x1F0003UL,
                   0x1F0004UL, 0x1F0005UL, 0x1F0006UL, 0x1F0007UL );
  for( ulong i=9UL; i<25UL; i++ ) st_s[ i ] = z;
  st_s[ 16 ] = wwv_bcast( 0x8000000000000000UL );

  uchar s_buf[ 8 ][ 272 ] WW_ATTR;
  fd_keccak_f1600_x8( st_s );
  fd_keccak_x8_extract_136( &s_buf[ 0 ][ 0 ], 272UL,   0UL, st_s, 0UL, 8UL );
  fd_keccak_f1600_x8( st_s );
  fd_keccak_x8_extract_136( &s_buf[ 0 ][ 0 ], 272UL, 136UL, st_s, 0UL, 8UL );

  fd_mldsa_poly_t s1    [ FD_MLDSA44_L ];
  fd_mldsa_poly_t s1_hat[ FD_MLDSA44_L ];
  fd_mldsa_poly_t s2    [ FD_MLDSA44_K ];
  for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) {
    fd_mldsa512_finish_rej_bounded_x8( &s1[ i ], s_buf[ i ], st_s, i );
    s1_hat[ i ] = s1[ i ];
    fd_mldsa512_ntt( &s1_hat[ i ] );
  }
  for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
    fd_mldsa512_finish_rej_bounded_x8( &s2[ i ], s_buf[ FD_MLDSA44_L + i ], st_s, FD_MLDSA44_L + i );
  }

  /* Pack rho, K, s1, s2 into pk / sk */
  fd_memcpy( pk,        rho,   32UL );
  fd_memcpy( sk,        rho,   32UL );
  fd_memcpy( sk + 32UL, key_k, 32UL );
  for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) {
    fd_mldsa512_polyeta_pack( sk + 128UL + i * FD_MLDSA44_POLYETA_PACKED_SZ, &s1[ i ] );
  }
  for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
    fd_mldsa512_polyeta_pack( sk + 512UL + i * FD_MLDSA44_POLYETA_PACKED_SZ, &s2[ i ] );
  }

  /* Expand A_hat two rows at a time, compute t = INTT(A*s1) + s2, Power2Round -> t1, t0 */
  fd_mldsa_poly_t a_rows[ 2 ][ FD_MLDSA44_L ];
  fd_mldsa_poly_t t, t1, t0;
  for( ulong rb=0UL; rb<FD_MLDSA44_K; rb+=2UL ) {
    fd_mldsa512_expand_a_rows2( a_rows, rho, rb );
    for( ulong r=0UL; r<2UL; r++ ) {
      ulong row = rb + r;
      fd_mldsa512_pointwise_acc_l4( &t, a_rows[ r ], s1_hat );
      fd_mldsa512_intt_from_mont( &t );
      fd_mldsa512_poly_add( &t, &t, &s2[ row ] );
      fd_mldsa512_poly_caddsubq( &t );
      fd_mldsa512_poly_power2round( &t1, &t0, &t );
      fd_mldsa512_polyt1_pack( pk +  32UL + row * FD_MLDSA44_POLYT1_PACKED_SZ, &t1 );
      fd_mldsa512_polyt0_pack( sk + 896UL + row * FD_MLDSA44_POLYT0_PACKED_SZ, &t0 );
    }
  }

  /* tr = SHAKE256(pk, 64) */
  fd_shake_t sh;
  fd_shake_x1_init( &sh, FD_SHAKE256_RATE );
  fd_shake_x1_absorb( &sh, pk, FD_MLDSA44_PK_SZ );
  fd_shake_x1_fini( &sh, FD_SHAKE_PAD_BYTE );
  fd_shake_x1_squeeze( &sh, sk + 64UL, 64UL );

  fd_memzero_explicit( st1,      sizeof(st1)      );
  fd_memzero_explicit( expanded, sizeof(expanded) );
  fd_memzero_explicit( st_s,     sizeof(st_s)     );
  fd_memzero_explicit( s_buf,    sizeof(s_buf)    );
  fd_memzero_explicit( s1,       sizeof(s1)       );
  fd_memzero_explicit( s1_hat,   sizeof(s1_hat)   );
  fd_memzero_explicit( s2,       sizeof(s2)       );
  fd_memzero_explicit( &t,       sizeof(t)        );
  fd_memzero_explicit( &t0,      sizeof(t0)       );
  fd_shake_x1_zero( &sh );
}

/* Shared core for FIPS 204 Algorithm 7 (Sign_internal) and Algorithm 2 (Sign):
   - Zero setup NTTs: unpacks s1, s2 into 512B signed-byte negacyclic shift
     tables and t0 into 512-element int16 shift tables.
   - 2-way speculative batching (8-way ExpandMask, 2-way c_tilde + SampleInBall)
     checked strictly in order attempt 0 then attempt 1 (bit-exact FIPS 204).
   - Sparse int8 PSPM-TEE for c*s2 & c*s1 and int16-accumulated sparse c*t0
     (zero NTT(c), zero INTT(cs1/cs2/ct0)), checking r0 (57% reject) before z
     (45.6% reject) with 64-coeff early exit. */

static void FD_FN_SENSITIVE
fd_mldsa512_sign_core( uchar         sig[ FD_MLDSA44_SIG_SZ ],
                       uchar const * hdr,
                       ulong         hdr_sz,
                       uchar const * ctx,
                       ulong         ctx_sz,
                       uchar const * msg,
                       ulong         msg_sz,
                       uchar const   sk [ FD_MLDSA44_SK_SZ ],
                       uchar const   rnd[ FD_MLDSA44_RND_SZ ] ) {
  uchar const * rho   = sk;
  uchar const * key_k = sk + 32UL;
  uchar const * tr    = sk + 64UL;

  /* Unpack s1, s2 -> int8 negacyclic shift tables, t0 -> int16 shift tables (ZERO setup NTTs!) */
  schar s1_tab[ FD_MLDSA44_L ][ 512 ] WW_ATTR;
  schar s2_tab[ FD_MLDSA44_K ][ 512 ] WW_ATTR;
  short t0_tab[ FD_MLDSA44_K ][ 512 ] WW_ATTR;
  for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) {
    fd_mldsa512_polyeta_unpack_s8tab( s1_tab[ i ], sk + 128UL + i * FD_MLDSA44_POLYETA_PACKED_SZ );
  }
  for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
    fd_mldsa512_polyeta_unpack_s8tab( s2_tab[ i ], sk + 512UL + i * FD_MLDSA44_POLYETA_PACKED_SZ );
    fd_mldsa512_polyt0_unpack_s16tab( t0_tab[ i ], sk + 896UL + i * FD_MLDSA44_POLYT0_PACKED_SZ );
  }

  /* ExpandA(rho): 16 polynomials in 2 x8 SHAKE128 batches */
  fd_mldsa_poly_t mat[ FD_MLDSA44_K ][ FD_MLDSA44_L ];
  fd_mldsa512_expand_a_rows2( mat,       rho, 0UL );
  fd_mldsa512_expand_a_rows2( mat + 2UL, rho, 2UL );

  /* mu = SHAKE256(tr || M', 64) */
  uchar mu[ 64 ];
  fd_shake_t sh;
  fd_shake_x1_init( &sh, FD_SHAKE256_RATE );
  fd_shake_x1_absorb( &sh, tr,  64UL   );
  fd_shake_x1_absorb( &sh, hdr, hdr_sz );
  fd_shake_x1_absorb( &sh, ctx, ctx_sz );
  fd_shake_x1_absorb( &sh, msg, msg_sz );
  fd_shake_x1_fini( &sh, FD_SHAKE_PAD_BYTE );
  fd_shake_x1_squeeze( &sh, mu, 64UL );

  /* rho'' = SHAKE256(K || rnd || mu, 64) — 128 bytes < 136 rate, single x1 perm */
  ulong st_rpp[ 25 ] = {0};
  uchar * sb_rpp = (uchar *)st_rpp;
  fd_memcpy( sb_rpp,        key_k, 32UL );
  if( rnd ) fd_memcpy( sb_rpp + 32UL, rnd, 32UL );
  fd_memcpy( sb_rpp + 64UL, mu,    64UL );
  sb_rpp[ 128 ] = FD_SHAKE_PAD_BYTE;
  sb_rpp[ FD_SHAKE256_RATE - 1UL ] = (uchar)0x80;
  fd_keccak_f1600_x1( st_rpp );

  uchar rho_pp[ 64 ];
  fd_memcpy( rho_pp, sb_rpp, 64UL );

  /* Pre-load rho'' words for ExpandMask & free-lane prefetch */
  ulong rpp_w[ 8 ];
  wwv_t rpp8 [ 8 ];
  for( ulong i=0UL; i<8UL; i++ ) {
    rpp_w[ i ] = FD_LOAD( ulong, rho_pp + 8UL*i );
    rpp8 [ i ] = wwv_bcast( rpp_w[ i ] );
  }
  wwv_t const z8     = wwv_zero();
  ulong const hi80   = 0x8000000000000000UL;
  wwv_t const hi80_8 = wwv_bcast( hi80 );

  fd_mldsa_poly_t y    [ 2 ][ FD_MLDSA44_L ];
  fd_mldsa_poly_t y_hat[ FD_MLDSA44_L ];
  fd_mldsa_poly_t w0   [ 2 ][ FD_MLDSA44_K ];
  ushort          w1_nz[ 2 ][ FD_MLDSA44_K ][ 16 ];
  fd_mldsa_poly_t tmp;
  uchar w1_bytes[ 2 ][ FD_MLDSA44_K * FD_MLDSA44_POLYW1_PACKED_SZ ];
  uchar c_tilde [ 2 ][ FD_MLDSA44_CTILDE_SZ ];
  ulong ball_st [ 2 ][ 25 ];
  uchar y_buf   [ 8 ][ 576 ] WW_ATTR;
  ulong y23_st  [ 2 ][ 25 ];
  wwv_t st8     [ 25 ];
  wv_t  st4     [ 25 ];
  uchar hint_buf[ FD_MLDSA44_HINT_PACKED_SZ ];

  /* Batch 0: 8-way ExpandMask for attempts 0 & 1 (5 x8 perms) */
  ushort kappa = 0U;
  for( ulong i=0UL; i<8UL; i++ ) st8[ i ] = rpp8[ i ];
  st8[ 8 ] = wwv( 0x1F0000UL | 0UL, 0x1F0000UL | 1UL, 0x1F0000UL | 2UL, 0x1F0000UL | 3UL,
                  0x1F0000UL | 4UL, 0x1F0000UL | 5UL, 0x1F0000UL | 6UL, 0x1F0000UL | 7UL );
  for( ulong i=9UL; i<25UL; i++ ) st8[ i ] = z8;
  st8[ 16 ] = hi80_8;
  kappa = (ushort)(2UL * FD_MLDSA44_L);
  for( ulong blk=0UL; blk<4UL; blk++ ) {
    fd_keccak_f1600_x8( st8 );
    fd_keccak_x8_extract_136( &y_buf[ 0 ][ 0 ], 576UL, 136UL*blk, st8, 0UL, 8UL );
  }
  fd_keccak_f1600_x8( st8 );
  fd_keccak_x8_extract_32( &y_buf[ 0 ][ 0 ], 576UL, 544UL, st8, 0UL, 8UL );

  for(;;) {
    /* Compute y, w, decompose, w1_bytes, AND branchless triangle-inequality danger bitmasks! */
    ushort y_dmask [ 2 ][ FD_MLDSA44_L ][ 16 ];
    ushort w0_dmask[ 2 ][ FD_MLDSA44_K ][ 16 ];
    for( ulong a=0UL; a<2UL; a++ ) {
      for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) {
        fd_mldsa512_polyz_unpack_and_ntt_danger( &y[ a ][ i ], &y_hat[ i ], y_buf[ 4UL*a + i ], y_dmask[ a ][ i ] );
      }
      for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
        fd_mldsa512_pointwise_acc_l4( &tmp, mat[ i ], y_hat );
        fd_mldsa512_intt_from_mont( &tmp );
        fd_mldsa512_poly_decompose_pack_danger( w1_bytes[ a ] + i * FD_MLDSA44_POLYW1_PACKED_SZ,
                                                w1_nz[ a ][ i ], w0_dmask[ a ][ i ], &w0[ a ][ i ], &tmp );
      }
    }

    /* 4-way c_tilde[0..1] + ball[0..1] + FREE prefetch of next batch y[0..1] (100%) and y[2..3] (3/5)
       into y_buf[0..3] (safe: y_buf[0..7] already unpacked into y[0..1] above!) */
    fd_mldsa512_hash_mu_w1_ball_prefetch_x4( c_tilde, ball_st, y_buf, y23_st,
                                             mu, w1_bytes[ 0 ], w1_bytes[ 1 ], rpp_w, kappa );

    /* Validate attempt 0 first, then attempt 1 only if attempt 0 rejects */
    for( ulong a=0UL; a<2UL; a++ ) {
      uchar p_pos[ 64 ], p_neg[ 64 ];
      ulong n_pos, n_neg;
      fd_mldsa512_sample_in_ball_sparse( p_pos, &n_pos, p_neg, &n_neg, ball_st[ a ] );

      /* 1. Exact triangle-inequality filter on r0 (~1.68 danger coeffs = ~25 cyc!) */
      if( fd_mldsa512_check_danger_r0( w0[ a ], &s2_tab[ 0 ][ 0 ], &w0_dmask[ a ][ 0 ][ 0 ], p_pos, n_pos, p_neg, n_neg ) ) continue;

      /* 2. Exact triangle-inequality filter on z (~1.22 danger coeffs = ~18 cyc!) */
      if( fd_mldsa512_check_danger_z( y[ a ], &s1_tab[ 0 ][ 0 ], &y_dmask[ a ][ 0 ][ 0 ], p_pos, n_pos, p_neg, n_neg ) ) continue;

      /* 3. Attempt passed both r0 & z (~1.01x/sign!): compute full r0 = w0 - c*s2 */
      for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
        fd_mldsa512_sparse_sub_w0_all( &w0[ a ][ i ], s2_tab[ i ], p_pos, n_pos, p_neg, n_neg );
      }

      /* 4. Compute c*t0 + fused MakeHint & direct packing (4-ZMM simultaneous) */
      fd_memset( hint_buf, 0, sizeof(hint_buf) );
      ulong nhints = 0UL;
      int rej = 0;
      for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
        if( fd_mldsa512_sparse_ct0_hint_pack( hint_buf, &nhints, t0_tab[ i ],
                                              p_pos, n_pos, p_neg, n_neg,
                                              &w0[ a ][ i ], w1_nz[ a ][ i ] ) ) {
          rej = 1;
          break;
        }
        hint_buf[ FD_MLDSA44_OMEGA + i ] = (uchar)nhints;
      }
      if( rej ) continue;

      /* 5. Compute full z = y + c*s1 (4-ZMM all-at-once) and pack signature */
      for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) {
        fd_mldsa512_sparse_add_y_all( &y[ a ][ i ], s1_tab[ i ], p_pos, n_pos, p_neg, n_neg );
      }

      /* Accepted! Pack signature: c_tilde || z || hint */
      fd_memcpy( sig, c_tilde[ a ], FD_MLDSA44_CTILDE_SZ );
      for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) {
        fd_mldsa512_polyz_pack( sig + 32UL + i * FD_MLDSA44_POLYZ_PACKED_SZ, &y[ a ][ i ] );
      }
      fd_memcpy( sig + 32UL + FD_MLDSA44_L * FD_MLDSA44_POLYZ_PACKED_SZ, hint_buf, FD_MLDSA44_HINT_PACKED_SZ );
      goto done;
    }

    /* Both attempts rejected: finish next batch's ExpandMask in ONLY 2 x8 + 3 x4 (3,710 cyc vs 5,210 cyc)!
         - y_buf[0..1] are ALREADY 100% complete!
         - Lanes 4..5 of 2 x8 finish final 2 blocks (136B + 32B) of y_buf[2..3] from y23_st[0..1]
         - Lanes 0..3 of 2 x8 + 3 x4 compute all 5 blocks of y_buf[4..7] (kappa+4..kappa+7) */
    for( ulong i=0UL; i<8UL; i++ ) {
      ulong r = rpp_w[ i ];
      st8[ i ] = wwv( r, r, r, r, y23_st[ 0 ][ i ], y23_st[ 1 ][ i ], 0UL, 0UL );
    }
    st8[ 8 ] = wwv( 0x1F0000UL | (ulong)(ushort)(kappa + 4U),
                    0x1F0000UL | (ulong)(ushort)(kappa + 5U),
                    0x1F0000UL | (ulong)(ushort)(kappa + 6U),
                    0x1F0000UL | (ulong)(ushort)(kappa + 7U),
                    y23_st[ 0 ][ 8 ], y23_st[ 1 ][ 8 ], 0UL, 0UL );
    for( ulong i=9UL; i<25UL; i++ ) {
      st8[ i ] = wwv( 0UL, 0UL, 0UL, 0UL, y23_st[ 0 ][ i ], y23_st[ 1 ][ i ], 0UL, 0UL );
    }
    st8[ 16 ] = wwv( hi80, hi80, hi80, hi80, y23_st[ 0 ][ 16 ], y23_st[ 1 ][ 16 ], 0UL, 0UL );
    kappa = (ushort)(kappa + (ushort)(2UL * FD_MLDSA44_L));

    /* Perm 0 of 2 x8: y_buf[4..7] blk 0 (136B) + y_buf[2..3] blk 3 (136B at +408) */
    fd_keccak_f1600_x8( st8 );
    fd_keccak_x8_extract_136( &y_buf[ 4 ][ 0 ], 576UL,   0UL, st8, 0UL, 4UL );
    for( ulong i=0UL; i<17UL; i++ ) {
      uchar const * sp = (uchar const *)&st8[ i ];
      FD_STORE( ulong, y_buf[ 2 ] + 408UL + 8UL*i, FD_LOAD( ulong, sp + 32UL ) );
      FD_STORE( ulong, y_buf[ 3 ] + 408UL + 8UL*i, FD_LOAD( ulong, sp + 40UL ) );
    }

    /* Perm 1 of 2 x8: y_buf[4..7] blk 1 (136B) + y_buf[2..3] blk 4 (32B at +544 -> DONE!) */
    fd_keccak_f1600_x8( st8 );
    fd_keccak_x8_extract_136( &y_buf[ 4 ][ 0 ], 576UL, 136UL, st8, 0UL, 4UL );
    for( ulong i=0UL; i<4UL; i++ ) {
      uchar const * sp = (uchar const *)&st8[ i ];
      FD_STORE( ulong, y_buf[ 2 ] + 544UL + 8UL*i, FD_LOAD( ulong, sp + 32UL ) );
      FD_STORE( ulong, y_buf[ 3 ] + 544UL + 8UL*i, FD_LOAD( ulong, sp + 40UL ) );
    }

    /* Narrow Lanes 0..3 -> st4 (zero-cost low-256 cast!) for final 3 x4 perms of y_buf[4..7] */
    for( ulong i=0UL; i<25UL; i++ ) st4[ i ] = _mm512_castsi512_si256( st8[ i ] );
    fd_keccak_f1600_x4( st4 );
    fd_keccak_x4_extract_136( &y_buf[ 4 ][ 0 ], 576UL, 272UL, st4 );
    fd_keccak_f1600_x4( st4 );
    fd_keccak_x4_extract_136( &y_buf[ 4 ][ 0 ], 576UL, 408UL, st4 );
    fd_keccak_f1600_x4( st4 );
    fd_keccak_x4_extract_32 ( &y_buf[ 4 ][ 0 ], 576UL, 544UL, st4 );
  }

done:
  fd_shake_x1_zero( &sh );
  fd_memzero_explicit( st_rpp,   sizeof(st_rpp)   );
  fd_memzero_explicit( s1_tab,   sizeof(s1_tab)   );
  fd_memzero_explicit( s2_tab,   sizeof(s2_tab)   );
  fd_memzero_explicit( t0_tab,   sizeof(t0_tab)   );
  fd_memzero_explicit( mu,       sizeof(mu)       );
  fd_memzero_explicit( rho_pp,   sizeof(rho_pp)   );
  fd_memzero_explicit( rpp_w,    sizeof(rpp_w)    );
  fd_memzero_explicit( rpp8,     sizeof(rpp8)     );
  fd_memzero_explicit( st8,      sizeof(st8)      );
  fd_memzero_explicit( st4,      sizeof(st4)      );
  fd_memzero_explicit( y23_st,   sizeof(y23_st)   );
  fd_memzero_explicit( y_buf,    sizeof(y_buf)    );
  fd_memzero_explicit( y,        sizeof(y)        );
  fd_memzero_explicit( y_hat,    sizeof(y_hat)    );
  fd_memzero_explicit( w0,       sizeof(w0)       );
  fd_memzero_explicit( w1_nz,    sizeof(w1_nz)    );
  fd_memzero_explicit( w1_bytes, sizeof(w1_bytes) );
  fd_memzero_explicit( ball_st,  sizeof(ball_st)  );
  fd_memzero_explicit( &tmp,     sizeof(tmp)      );
}

/* Helper: finish one Verify row given a_row[0..3], z[0..3], c_invr/sh,
   pk t1 bytes, and h_mask -> packs w1[row] (192 bytes) into w1_out. */

static inline void
fd_mldsa512_verify_finish_row( uchar                   w1_out[ FD_MLDSA44_POLYW1_PACKED_SZ ],
                               fd_mldsa_poly_t const   a_row [ FD_MLDSA44_L ],
                               fd_mldsa_poly_t const   z     [ FD_MLDSA44_L ],
                               fd_mldsa_poly_t const * c_invr,
                               fd_mldsa_poly_t const * c_sh,
                               fd_mldsa_poly_t const * c_sh_od,
                               uchar const             t1_in [ FD_MLDSA44_POLYT1_PACKED_SZ ],
                               ulong const             h_mask[ 4 ] ) {
  fd_mldsa_poly_t az, t1;
  fd_mldsa512_polyt1_unpack_shiftl_ntt( &t1, t1_in );
  fd_mldsa512_pointwise_acc_l4_sub_shoup( &az, a_row, z, &t1, c_invr, c_sh, c_sh_od );
  fd_mldsa512_intt_from_mont( &az );
  fd_mldsa512_poly_use_hint_pack( w1_out, &az, h_mask );
}

/* Shared core for FIPS 204 Algorithm 8 (Verify_internal) and Algorithm 3 (Verify).
   Row-wise fused Keccak schedule (5 x8 + 5 x8 + 5 x4 + 3 x1 = 18 perms,
   hitting the exact 18-perm serial critical-path floor tr(10)->mu(1)->H(7)):
     - Pass 1 (5 x8): Lane 0 = tr blks 0..4, Lanes 1..4 = A[0][0..3],
                      Lanes 5..6 = A[1][0..1], Lane 7 = SampleInBall (blk 0).
                      Then compute c_hat and w1[0]!
     - Pass 2 (5 x8): Lane 0 = tr blks 5..9 -> tr done, Lanes 1..2 = A[1][2..3],
                      Lanes 3..6 = A[2][0..3], Lane 7 = A[3][0].
                      Then compute w1[1] and w1[2]!
     - Pass 3 (5 x4): Lanes 0..2 = A[3][1..3], Lane 3 = mu (blk 0) followed by
                      H(mu||w1) blocks 0..3 (blks 1..4) — 4/4 lanes 100% full!
     - Pass 4 (3 x1): compute w1[3], absorb only the last 3 blocks of H(mu||w1). */

static int
fd_mldsa512_verify_core( uchar const   sig[ FD_MLDSA44_SIG_SZ ],
                         uchar const * hdr,
                         ulong         hdr_sz,
                         uchar const * ctx,
                         ulong         ctx_sz,
                         uchar const * msg,
                         ulong         msg_sz,
                         uchar const   pk [ FD_MLDSA44_PK_SZ ] ) {
  uchar const * rho     = pk;
  uchar const * c_tilde = sig;

  /* Unpack hints first (fast reject on malformed hints) */
  ulong h_mask[ FD_MLDSA44_K ][ 4 ];
  if( FD_UNLIKELY( fd_mldsa512_hint_unpack_mask( h_mask, sig + 32UL + FD_MLDSA44_L * FD_MLDSA44_POLYZ_PACKED_SZ ) ) ) {
    return FD_MLDSA_ERR_SIG;
  }

  /* Fused unpack + norm check + Shoup NTT of z[0..3] */
  fd_mldsa_poly_t z[ FD_MLDSA44_L ];
  for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) {
    if( FD_UNLIKELY( fd_mldsa512_polyz_unpack_chknorm_ntt( &z[ i ], sig + 32UL + i * FD_MLDSA44_POLYZ_PACKED_SZ,
                                                           FD_MLDSA44_GAMMA1 - FD_MLDSA44_BETA ) ) ) {
      return FD_MLDSA_ERR_SIG;
    }
  }

  ulong const hi80 = 0x8000000000000000UL;
  wwv_t const z8   = wwv_zero();

  /* Pass 1 (5 x8):
       Lane 0    = tr blks 0..4 (pk[0..679])
       Lanes 1..4 = A[0][0..3]
       Lanes 5..6 = A[1][0..1]
       Lane 7    = SampleInBall(c_tilde) (done after blk 0!) */
  wwv_t st8[ 25 ];
  for( ulong i=0UL; i<4UL; i++ ) {
    ulong rv = FD_LOAD( ulong, rho     + 8UL*i );
    ulong cv = FD_LOAD( ulong, c_tilde + 8UL*i );
    st8[ i ] = wwv( rv, rv, rv, rv, rv, rv, rv, cv ); /* pk[0..31] == rho[0..31] */
  }
  st8[ 4 ] = wwv( FD_LOAD( ulong, pk + 32UL ),
                  0x1F0000UL, 0x1F0001UL, 0x1F0002UL, 0x1F0003UL, /* A[0][0..3] */
                  0x1F0100UL, 0x1F0101UL,                         /* A[1][0..1] */
                  0x1FUL );                                       /* SampleInBall */
  for( ulong i=5UL; i<17UL; i++ ) {
    st8[ i ] = wwv_zext_u64( FD_LOAD( ulong, pk + 8UL*i ) );
  }
  for( ulong i=17UL; i<25UL; i++ ) st8[ i ] = z8;
  st8[ 16 ] = wwv( FD_LOAD( ulong, pk + 128UL ), 0UL, 0UL, 0UL, 0UL, 0UL, 0UL, hi80 );
  st8[ 20 ] = wwv( 0UL, hi80, hi80, hi80, hi80, hi80, hi80, 0UL );

  uchar abuf8[ 8 ][ 896 ] WW_ATTR;
  ulong ball_st[ 25 ];
  for( ulong blk=0UL; blk<5UL; blk++ ) {
    if( blk > 0UL ) {
      uchar const * p = pk + 136UL*blk;
      for( ulong i=0UL; i<17UL; i++ ) {
        st8[ i ] = wwv_xor( st8[ i ], wwv_zext_u64( FD_LOAD( ulong, p + 8UL*i ) ) );
      }
    }
    fd_keccak_f1600_x8( st8 );
    fd_keccak_x8_extract_168( &abuf8[ 0 ][ 0 ], 896UL, 168UL*blk, st8, 1UL, 7UL );
    if( blk == 0UL ) fd_keccak_x8_extract_state( ball_st, st8, 7UL );
  }

  /* Extract tr state after blk 4 before overwriting st8 */
  ulong tr_st[ 25 ];
  fd_keccak_x8_extract_state( tr_st, st8, 0UL );

  /* SampleInBall + Shoup NTT(c) + Shoup prep for c * R^-1 */
  fd_mldsa_poly_t c_hat, c_invr, c_sh, c_sh_od;
  fd_mldsa512_sample_in_ball_from_state( &c_hat, ball_st );
  fd_mldsa512_ntt( &c_hat );
  fd_mldsa512_shoup_prep_invr( &c_invr, &c_sh, &c_sh_od, &c_hat );

  /* Contiguous H(mu || w1[0..3]) input buffer: [0..63]=mu, [64..831]=w1[0..3] */
  uchar h_buf[ 64UL + FD_MLDSA44_K * FD_MLDSA44_POLYW1_PACKED_SZ ] WW_ATTR;

  /* Finish Row 0 -> w1[0] into h_buf[64..255], and A[1][0..1] into a_row[0..1] */
  fd_mldsa_poly_t a_row[ FD_MLDSA44_L ];
  fd_mldsa512_finish_rej_ntt_x8( &a_row[ 0 ], abuf8[ 1 ], st8, 1UL );
  fd_mldsa512_finish_rej_ntt_x8( &a_row[ 1 ], abuf8[ 2 ], st8, 2UL );
  fd_mldsa512_finish_rej_ntt_x8( &a_row[ 2 ], abuf8[ 3 ], st8, 3UL );
  fd_mldsa512_finish_rej_ntt_x8( &a_row[ 3 ], abuf8[ 4 ], st8, 4UL );
  fd_mldsa512_verify_finish_row( h_buf + 64UL + 0UL * FD_MLDSA44_POLYW1_PACKED_SZ,
                                 a_row, z, &c_invr, &c_sh, &c_sh_od,
                                 pk + 32UL + 0UL * FD_MLDSA44_POLYT1_PACKED_SZ, h_mask[ 0 ] );

  fd_mldsa512_finish_rej_ntt_x8( &a_row[ 0 ], abuf8[ 5 ], st8, 5UL );
  fd_mldsa512_finish_rej_ntt_x8( &a_row[ 1 ], abuf8[ 6 ], st8, 6UL );

  /* Pass 2 (5 x8):
       Lane 0     = tr blks 5..9 (pk[680..1311] + pad) -> tr done!
       Lanes 1..2 = A[1][2..3]
       Lanes 3..6 = A[2][0..3]
       Lane 7     = A[3][0] */
  for( ulong i=0UL; i<4UL; i++ ) {
    ulong rv = FD_LOAD( ulong, rho + 8UL*i );
    ulong tv = tr_st[ i ] ^ FD_LOAD( ulong, pk + 680UL + 8UL*i );
    st8[ i ] = wwv( tv, rv, rv, rv, rv, rv, rv, rv );
  }
  st8[ 4 ] = wwv( tr_st[ 4 ] ^ FD_LOAD( ulong, pk + 680UL + 32UL ),
                  0x1F0102UL, 0x1F0103UL,                         /* A[1][2..3] */
                  0x1F0200UL, 0x1F0201UL, 0x1F0202UL, 0x1F0203UL, /* A[2][0..3] */
                  0x1F0300UL );                                   /* A[3][0]    */
  for( ulong i=5UL; i<17UL; i++ ) {
    st8[ i ] = wwv_zext_u64( tr_st[ i ] ^ FD_LOAD( ulong, pk + 680UL + 8UL*i ) );
  }
  for( ulong i=17UL; i<25UL; i++ ) st8[ i ] = wwv_zext_u64( tr_st[ i ] );
  st8[ 20 ] = wwv( tr_st[ 20 ], hi80, hi80, hi80, hi80, hi80, hi80, hi80 );

  for( ulong blk=0UL; blk<5UL; blk++ ) {
    if( blk > 0UL && blk < 4UL ) {
      uchar const * p = pk + 680UL + 136UL*blk;
      for( ulong i=0UL; i<17UL; i++ ) {
        st8[ i ] = wwv_xor( st8[ i ], wwv_zext_u64( FD_LOAD( ulong, p + 8UL*i ) ) );
      }
    } else if( blk == 4UL ) {
      uchar const * p = pk + 9UL * 136UL;
      for( ulong i=0UL; i<11UL; i++ ) {
        st8[ i ] = wwv_xor( st8[ i ], wwv_zext_u64( FD_LOAD( ulong, p + 8UL*i ) ) );
      }
      st8[ 11 ] = wwv_xor( st8[ 11 ], wwv_zext_u64( 0x1FUL ) );
      st8[ 16 ] = wwv_xor( st8[ 16 ], wwv_zext_u64( hi80   ) );
    }
    fd_keccak_f1600_x8( st8 );
    fd_keccak_x8_extract_168( &abuf8[ 0 ][ 0 ], 896UL, 168UL*blk, st8, 1UL, 8UL );
  }

  /* Extract tr[64] from Lane 0! */
  uchar tr[ 64 ];
  for( ulong i=0UL; i<8UL; i++ ) {
    FD_STORE( ulong, tr + 8UL*i, FD_LOAD( ulong, (uchar const *)&st8[ i ] ) );
  }

  /* Finish Row 1 -> w1[1], Row 2 -> w1[2], and A[3][0] -> a_row[0] */
  fd_mldsa512_finish_rej_ntt_x8( &a_row[ 2 ], abuf8[ 1 ], st8, 1UL );
  fd_mldsa512_finish_rej_ntt_x8( &a_row[ 3 ], abuf8[ 2 ], st8, 2UL );
  fd_mldsa512_verify_finish_row( h_buf + 64UL + 1UL * FD_MLDSA44_POLYW1_PACKED_SZ,
                                 a_row, z, &c_invr, &c_sh, &c_sh_od,
                                 pk + 32UL + 1UL * FD_MLDSA44_POLYT1_PACKED_SZ, h_mask[ 1 ] );

  fd_mldsa512_finish_rej_ntt_x8( &a_row[ 0 ], abuf8[ 3 ], st8, 3UL );
  fd_mldsa512_finish_rej_ntt_x8( &a_row[ 1 ], abuf8[ 4 ], st8, 4UL );
  fd_mldsa512_finish_rej_ntt_x8( &a_row[ 2 ], abuf8[ 5 ], st8, 5UL );
  fd_mldsa512_finish_rej_ntt_x8( &a_row[ 3 ], abuf8[ 6 ], st8, 6UL );
  fd_mldsa512_verify_finish_row( h_buf + 64UL + 2UL * FD_MLDSA44_POLYW1_PACKED_SZ,
                                 a_row, z, &c_invr, &c_sh, &c_sh_od,
                                 pk + 32UL + 2UL * FD_MLDSA44_POLYT1_PACKED_SZ, h_mask[ 2 ] );

  fd_mldsa512_finish_rej_ntt_x8( &a_row[ 0 ], abuf8[ 7 ], st8, 7UL );

  /* Pass 3 (5 x4):
       Lanes 0..2 = A[3][1..3] (5 blocks)
       Lane 3     = row-wise streaming H(mu || w1[0..2])!
         - Fast path (mu_tot < 136): blk 0 computes mu; blks 1..4 absorb H blocks 0..3.
         - Long msg  (mu_tot >= 136): mu computed first via x1; blks 0..3 absorb H blocks 0..3. */
  ulong const mu_tot     = 64UL + hdr_sz + ctx_sz + msg_sz;
  int   const mu_one_blk = (mu_tot < FD_SHAKE256_RATE);
  ulong lane3_in[ 17 ]   = {0};
  if( FD_LIKELY( mu_one_blk ) ) {
    uchar * mp = (uchar *)lane3_in;
    fd_memcpy( mp, tr, 64UL );
    ulong off = 64UL;
    if( hdr_sz ) { fd_memcpy( mp + off, hdr, hdr_sz ); off += hdr_sz; }
    if( ctx_sz ) { fd_memcpy( mp + off, ctx, ctx_sz ); off += ctx_sz; }
    if( msg_sz ) { fd_memcpy( mp + off, msg, msg_sz ); off += msg_sz; }
    mp[ off ] = FD_SHAKE_PAD_BYTE;
    mp[ FD_SHAKE256_RATE - 1UL ] ^= (uchar)0x80;
  } else {
    fd_shake_t sh;
    fd_shake_x1_init( &sh, FD_SHAKE256_RATE );
    fd_shake_x1_absorb( &sh, tr,  64UL   );
    fd_shake_x1_absorb( &sh, hdr, hdr_sz );
    fd_shake_x1_absorb( &sh, ctx, ctx_sz );
    fd_shake_x1_absorb( &sh, msg, msg_sz );
    fd_shake_x1_fini( &sh, FD_SHAKE_PAD_BYTE );
    fd_shake_x1_squeeze( &sh, h_buf, 64UL );
    for( ulong i=0UL; i<17UL; i++ ) lane3_in[ i ] = FD_LOAD( ulong, h_buf + 8UL*i );
  }

  wv_t st4[ 25 ];
  wv_t z4 = wv_zero();
  for( ulong i=0UL; i<4UL; i++ ) {
    ulong rv = FD_LOAD( ulong, rho + 8UL*i );
    st4[ i ] = wv( rv, rv, rv, lane3_in[ i ] );
  }
  st4[ 4 ] = wv( 0x1F0301UL, 0x1F0302UL, 0x1F0303UL, lane3_in[ 4 ] );
  for( ulong i=5UL; i<17UL; i++ ) st4[ i ] = wv( 0UL, 0UL, 0UL, lane3_in[ i ] );
  for( ulong i=17UL; i<25UL; i++ ) st4[ i ] = z4;
  st4[ 20 ] = wv( hi80, hi80, hi80, 0UL );

  ulong h_st[ 25 ];

  /* Block 0 of Pass 3 */
  fd_keccak_f1600_x4( st4 );
  fd_keccak_x4_extract_168_lo3( abuf8[ 0 ], abuf8[ 1 ], abuf8[ 2 ], st4 );

  if( FD_LIKELY( mu_one_blk ) ) {
    /* Extract mu into h_buf[0..63], then reset Lane 3 and load H Block 0 (h_buf[0..135]) */
    for( ulong i=0UL; i<8UL; i++ ) {
      FD_STORE( ulong, h_buf + 8UL*i, FD_LOAD( ulong, (uchar const *)&st4[ i ] + 24UL ) );
    }
    for( ulong i=0UL; i<17UL; i++ ) {
      st4[ i ] = _mm256_mask_blend_epi64( 0x8U, st4[ i ], _mm256_set1_epi64x( (long long)FD_LOAD( ulong, h_buf + 8UL*i ) ) );
    }
    for( ulong i=17UL; i<25UL; i++ ) {
      st4[ i ] = _mm256_mask_blend_epi64( 0x8U, st4[ i ], z4 );
    }
  } else {
    /* H Block 0 done; XOR Lane 3 with H Block 1 (h_buf[136..271]) */
    for( ulong i=0UL; i<17UL; i++ ) {
      st4[ i ] = wv_xor( st4[ i ], wv( 0UL, 0UL, 0UL, FD_LOAD( ulong, h_buf + 136UL + 8UL*i ) ) );
    }
  }

  /* Blocks 1..4 of Pass 3 */
  for( ulong blk=1UL; blk<5UL; blk++ ) {
    fd_keccak_f1600_x4( st4 );
    fd_keccak_x4_extract_168_lo3( abuf8[ 0 ] + 168UL*blk, abuf8[ 1 ] + 168UL*blk, abuf8[ 2 ] + 168UL*blk, st4 );
    if( FD_LIKELY( mu_one_blk ) ) {
      if( blk < 4UL ) {
        uchar const * p = h_buf + 136UL*blk; /* H Blocks 1, 2, 3 */
        for( ulong i=0UL; i<17UL; i++ ) {
          st4[ i ] = wv_xor( st4[ i ], wv( 0UL, 0UL, 0UL, FD_LOAD( ulong, p + 8UL*i ) ) );
        }
      }
    } else {
      if( blk < 3UL ) {
        uchar const * p = h_buf + 136UL*(blk + 1UL); /* H Blocks 2, 3 */
        for( ulong i=0UL; i<17UL; i++ ) {
          st4[ i ] = wv_xor( st4[ i ], wv( 0UL, 0UL, 0UL, FD_LOAD( ulong, p + 8UL*i ) ) );
        }
      } else if( blk == 3UL ) {
        fd_keccak_x4_extract_state( h_st, st4, 3UL );
      }
    }
  }
  if( FD_LIKELY( mu_one_blk ) ) fd_keccak_x4_extract_state( h_st, st4, 3UL );

  /* Finish Row 3 -> w1[3] into h_buf[640..831] */
  fd_mldsa512_finish_rej_ntt_x4( &a_row[ 1 ], abuf8[ 0 ], st4, 0UL );
  fd_mldsa512_finish_rej_ntt_x4( &a_row[ 2 ], abuf8[ 1 ], st4, 1UL );
  fd_mldsa512_finish_rej_ntt_x4( &a_row[ 3 ], abuf8[ 2 ], st4, 2UL );
  fd_mldsa512_verify_finish_row( h_buf + 64UL + 3UL * FD_MLDSA44_POLYW1_PACKED_SZ,
                                 a_row, z, &c_invr, &c_sh, &c_sh_od,
                                 pk + 32UL + 3UL * FD_MLDSA44_POLYT1_PACKED_SZ, h_mask[ 3 ] );

  /* Pass 4 (ONLY 3 x1 perms — H Blocks 4, 5, 6!):
       Block 4 = h_buf[544..679]
       Block 5 = h_buf[680..815]
       Block 6 = h_buf[816..831] (16B) || 0x1F || ... || 0x80 */
  for( ulong blk=4UL; blk<6UL; blk++ ) {
    uchar const * p = h_buf + 136UL*blk;
    for( ulong i=0UL; i<17UL; i++ ) h_st[ i ] ^= FD_LOAD( ulong, p + 8UL*i );
    fd_keccak_f1600_x1( h_st );
  }
  h_st[  0 ] ^= FD_LOAD( ulong, h_buf + 816UL );
  h_st[  1 ] ^= FD_LOAD( ulong, h_buf + 824UL );
  h_st[  2 ] ^= 0x1FUL;
  h_st[ 16 ] ^= hi80;
  fd_keccak_f1600_x1( h_st );

  return fd_memeq( c_tilde, h_st, FD_MLDSA44_CTILDE_SZ ) ? FD_MLDSA_SUCCESS : FD_MLDSA_ERR_SIG;
}

void FD_FN_SENSITIVE
fd_mldsa44_sign_internal( uchar         sig[ FD_MLDSA44_SIG_SZ ],
                          uchar const * msg,
                          ulong         msg_sz,
                          uchar const   sk [ FD_MLDSA44_SK_SZ ],
                          uchar const   rnd[ FD_MLDSA44_RND_SZ ] ) {
  fd_mldsa512_sign_core( sig, NULL, 0UL, NULL, 0UL, msg, msg_sz, sk, rnd );
}

int
fd_mldsa44_verify_internal( uchar const   sig[ FD_MLDSA44_SIG_SZ ],
                            uchar const * msg,
                            ulong         msg_sz,
                            uchar const   pk [ FD_MLDSA44_PK_SZ ] ) {
  return fd_mldsa512_verify_core( sig, NULL, 0UL, NULL, 0UL, msg, msg_sz, pk );
}

int FD_FN_SENSITIVE
fd_mldsa44_sign( uchar         sig[ FD_MLDSA44_SIG_SZ ],
                 uchar const * msg,
                 ulong         msg_sz,
                 uchar const * ctx,
                 ulong         ctx_sz,
                 uchar const   sk [ FD_MLDSA44_SK_SZ ],
                 uchar const   rnd[ FD_MLDSA44_RND_SZ ] ) {
  if( FD_UNLIKELY( ctx_sz > FD_MLDSA44_CTX_MAX_SZ ) ) return FD_MLDSA_ERR_INVAL;
  uchar hdr[ 2 ] = { 0, (uchar)ctx_sz };
  fd_mldsa512_sign_core( sig, hdr, 2UL, ctx, ctx_sz, msg, msg_sz, sk, rnd );
  return FD_MLDSA_SUCCESS;
}

int
fd_mldsa44_verify( uchar const   sig[ FD_MLDSA44_SIG_SZ ],
                   uchar const * msg,
                   ulong         msg_sz,
                   uchar const * ctx,
                   ulong         ctx_sz,
                   uchar const   pk [ FD_MLDSA44_PK_SZ ] ) {
  if( FD_UNLIKELY( ctx_sz > FD_MLDSA44_CTX_MAX_SZ ) ) return FD_MLDSA_ERR_INVAL;
  uchar hdr[ 2 ] = { 0, (uchar)ctx_sz };
  return fd_mldsa512_verify_core( sig, hdr, 2UL, ctx, ctx_sz, msg, msg_sz, pk );
}

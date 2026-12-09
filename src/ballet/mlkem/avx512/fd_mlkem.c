#include "../fd_mlkem_private.h"
#include "fd_mlkem_keccak.h"
#include "fd_mlkem_poly.h"

/* Finish rejection sampling for a single polynomial from its initial
   3-block (504-byte) SHAKE128 squeeze, continuing with 1-way XMM Keccak
   blocks in the rare (~1.5%) case that fewer than 256 coefficients were
   accepted. */

static inline void
fd_mlkem512_finish_sample_ntt_x8( fd_mlkem_poly512_t * r,
                                  uchar const          buf[ 528 ],
                                  wwv_t const          x8_st[ 25 ],
                                  ulong                lane ) {
  short tmp[ 288 ] WW_ATTR;
  ulong ctr = fd_mlkem512_rej_uniform_buf( tmp, 0UL, buf, 504UL );
  if( FD_UNLIKELY( ctr < 256UL ) ) {
    ulong st[ 25 ];
    fd_keccak_x8_extract_state( st, x8_st, lane );
    while( ctr < 256UL ) {
      fd_keccak_f1600_x1( st );
      ctr = fd_mlkem512_rej_uniform_buf( tmp, ctr, (uchar const *)st, 168UL );
    }
  }
  fd_memcpy( r->coeff, tmp, 256UL * sizeof(short) );
}

static inline void
fd_mlkem512_finish_sample_ntt_x4( fd_mlkem_poly512_t * r,
                                  uchar const          buf[ 528 ],
                                  wv_t const           x4_st[ 25 ],
                                  ulong                lane ) {
  short tmp[ 288 ] WW_ATTR;
  ulong ctr = fd_mlkem512_rej_uniform_buf( tmp, 0UL, buf, 504UL );
  if( FD_UNLIKELY( ctr < 256UL ) ) {
    ulong st[ 25 ];
    fd_keccak_x4_extract_state( st, x4_st, lane );
    while( ctr < 256UL ) {
      fd_keccak_f1600_x1( st );
      ctr = fd_mlkem512_rej_uniform_buf( tmp, ctr, (uchar const *)st, 168UL );
    }
  }
  fd_memcpy( r->coeff, tmp, 256UL * sizeof(short) );
}

static inline void
fd_mlkem512_finish_sample_ntt_x1( fd_mlkem_poly512_t * r,
                                  uchar const          buf[ 528 ],
                                  ulong                st[ 25 ] ) {
  short tmp[ 288 ] WW_ATTR;
  ulong ctr = fd_mlkem512_rej_uniform_buf( tmp, 0UL, buf, 504UL );
  while( FD_UNLIKELY( ctr < 256UL ) ) {
    fd_keccak_f1600_x1( st );
    ctr = fd_mlkem512_rej_uniform_buf( tmp, ctr, (uchar const *)st, 168UL );
  }
  fd_memcpy( r->coeff, tmp, 256UL * sizeof(short) );
}

/* K-PKE.Encrypt given pre-sampled matrix A[9] (row-major: A[3*i + j] =
   SampleNTT(rho || j || i)) and public key vector t[3].
   Batches all 7 PRF(r_in, 0..6) calls into a single 8-way AVX-512
   Keccak-f[1600]x8 permutation. */

static void FD_FN_SENSITIVE
fd_mlkem512_kpke_encrypt_with_A( uchar                    ct  [ FD_MLKEM768_CT_SZ ],
                                 fd_mlkem_poly512_t const A   [ 9 ],
                                 fd_mlkem_poly512_t const t   [ 3 ],
                                 uchar const              m   [ 32 ],
                                 uchar const              r_in[ 32 ] ) {
  /* Single 8-way Keccak for PRF(r_in, 0..6): y[0..2], e1[0..2], e2 */
  wwv_t prf_st[ 25 ];
  wwv_t z = wwv_zero();
  for( ulong i=0UL; i<4UL; i++ ) {
    prf_st[ i ] = wwv_bcast( FD_LOAD( ulong, r_in + 8UL*i ) );
  }
  prf_st[ 4 ] = wwv( 0x1F00UL, 0x1F01UL, 0x1F02UL, 0x1F03UL,
                     0x1F04UL, 0x1F05UL, 0x1F06UL, 0x1F07UL );
  for( ulong i=5UL; i<25UL; i++ ) prf_st[ i ] = z;
  prf_st[ 16 ] = wwv_bcast( 0x8000000000000000UL );

  fd_keccak_f1600_x8( prf_st );

  uchar prf_buf[ 8 ][ 128 ] WW_ATTR;
  fd_mlkem_x8_extract_128( prf_buf, prf_st, 7UL );

  fd_mlkem_poly512_t     y      [ 3 ];
  fd_mlkem_mulcache512_t y_cache[ 3 ];
  fd_mlkem_poly512_t     u;
  fd_mlkem_poly512_t     e1;
  fd_mlkem_poly512_t     v;
  fd_mlkem_poly512_t     e2;

  for( ulong i=0UL; i<3UL; i++ ) {
    fd_mlkem512_cbd_eta2_from_buf( &y[ i ], prf_buf[ i ] );
    fd_mlkem512_ntt( &y[ i ] );
    fd_mlkem512_mulcache_compute( &y_cache[ i ], &y[ i ] );
  }

  for( ulong i=0UL; i<3UL; i++ ) {
    /* Row i of A^T is column i of A: (A[0][i], A[1][i], A[2][i]) */
    fd_mlkem512_basemul_k3( &u, &A[ i ], &A[ 3UL + i ], &A[ 6UL + i ], y_cache );
    fd_mlkem512_intt( &u );
    fd_mlkem512_cbd_eta2_from_buf( &e1, prf_buf[ 3UL + i ] );
    fd_mlkem512_poly_add_reduce_pos( &u, &u, &e1 );
    fd_mlkem512_poly_compress_d10( ct + i * FD_MLKEM768_DU_SZ, &u );
  }

  fd_mlkem512_basemul_k3( &v, &t[ 0 ], &t[ 1 ], &t[ 2 ], y_cache );
  fd_mlkem512_intt( &v );
  fd_mlkem512_cbd_eta2_from_buf( &e2, prf_buf[ 6 ] );
  fd_mlkem512_poly_from_msg( &u, m );
  fd_mlkem512_poly_add( &v, &v, &e2 );
  fd_mlkem512_poly_add_reduce_pos( &v, &v, &u );
  fd_mlkem512_poly_compress_d4( ct + 3UL * FD_MLKEM768_DU_SZ, &v );

  fd_memzero_explicit( prf_st,  sizeof(prf_st)  );
  fd_memzero_explicit( prf_buf, sizeof(prf_buf) );
  fd_memzero_explicit( y,       sizeof(y)       );
  fd_memzero_explicit( y_cache, sizeof(y_cache) );
  fd_memzero_explicit( &u,      sizeof(u)       );
  fd_memzero_explicit( &e1,     sizeof(e1)      );
  fd_memzero_explicit( &v,      sizeof(v)       );
  fd_memzero_explicit( &e2,     sizeof(e2)      );
}

/* Keygen Keccak schedule (4 x8 + 3 x1 total, down from 34 x1):
     - G(d || 3): 1 x1 Keccak
     - PRF(sigma, 0..5) [lanes 0..5] + A[2][2] blk 0 [lane 6]: 1 x8 Keccak
     - A[0][0]..A[2][1] blks 0..2 [lanes 0..7]: 3 x8 Keccak
     - A[2][2] blks 1..2: 2 x1 Keccak */

void FD_FN_SENSITIVE
fd_mlkem768_keygen( uchar       ek  [ FD_MLKEM768_EK_SZ ],
                    uchar const seed[ FD_MLKEM768_SEED_SZ ] ) {
  uchar rho_sigma[ 64 ];
  fd_mlkem512_g_33( rho_sigma, seed, (uchar)FD_MLKEM768_K );
  uchar const * rho   = rho_sigma;
  uchar const * sigma = rho_sigma + 32UL;

  /* Batch 1: PRF(sigma, 0..5) in lanes 0..5 + A[2][2] block 0 in lane 6 */
  wwv_t st1[ 25 ];
  wwv_t z = wwv_zero();
  for( ulong i=0UL; i<4UL; i++ ) {
    ulong sv = FD_LOAD( ulong, sigma + 8UL*i );
    ulong rv = FD_LOAD( ulong, rho   + 8UL*i );
    st1[ i ] = wwv( sv, sv, sv, sv, sv, sv, rv, 0UL );
  }
  st1[ 4 ] = wwv( 0x1F00UL, 0x1F01UL, 0x1F02UL, 0x1F03UL,
                  0x1F04UL, 0x1F05UL, 0x1F0202UL, 0UL );
  for( ulong i=5UL; i<25UL; i++ ) st1[ i ] = z;
  ulong const hi80 = 0x8000000000000000UL;
  st1[ 16 ] = wwv( hi80, hi80, hi80, hi80, hi80, hi80, 0UL, 0UL );
  st1[ 20 ] = wwv( 0UL,  0UL,  0UL,  0UL,  0UL,  0UL,  hi80, 0UL );

  fd_keccak_f1600_x8( st1 );

  uchar prf_buf[ 8 ][ 128 ] WW_ATTR;
  fd_mlkem_x8_extract_128( prf_buf, st1, 6UL );

  /* Finish A[2][2] blocks 1..2 from lane 6 of st1 */
  ulong a22_st[ 25 ];
  uchar a22_buf[ 528 ] WW_ATTR;
  fd_keccak_x8_extract_state( a22_st, st1, 6UL );
  fd_memcpy( a22_buf +   0UL, a22_st, 168UL );
  fd_keccak_f1600_x1( a22_st );
  fd_memcpy( a22_buf + 168UL, a22_st, 168UL );
  fd_keccak_f1600_x1( a22_st );
  fd_memcpy( a22_buf + 336UL, a22_st, 168UL );

  /* Batch 2: A[0][0]..A[2][1] (8 entries) x 3 blocks in 8-way Keccak */
  wwv_t ast[ 25 ];
  for( ulong i=0UL; i<4UL; i++ ) {
    ast[ i ] = wwv_bcast( FD_LOAD( ulong, rho + 8UL*i ) );
  }
  /* A[i][j] = SampleNTT(rho || j || i) -> byte 32 = j, byte 33 = i */
  ast[ 4 ] = wwv( 0x1F0000UL, 0x1F0001UL, 0x1F0002UL, /* A[0][0..2] */
                  0x1F0100UL, 0x1F0101UL, 0x1F0102UL, /* A[1][0..2] */
                  0x1F0200UL, 0x1F0201UL );           /* A[2][0..1] */
  for( ulong i=5UL; i<25UL; i++ ) ast[ i ] = z;
  ast[ 20 ] = wwv_bcast( hi80 );

  uchar abuf[ 8 ][ 528 ] WW_ATTR;
  fd_keccak_f1600_x8( ast );
  fd_mlkem_x8_extract_168( abuf,   0UL, ast, 0UL, 8UL );
  fd_keccak_f1600_x8( ast );
  fd_mlkem_x8_extract_168( abuf, 168UL, ast, 0UL, 8UL );
  fd_keccak_f1600_x8( ast );
  fd_mlkem_x8_extract_168( abuf, 336UL, ast, 0UL, 8UL );

  /* Sample s[0..2], NTT, mulcache */
  fd_mlkem_poly512_t     s      [ 3 ];
  fd_mlkem_mulcache512_t s_cache[ 3 ];
  for( ulong i=0UL; i<3UL; i++ ) {
    fd_mlkem512_cbd_eta2_from_buf( &s[ i ], prf_buf[ i ] );
    fd_mlkem512_ntt( &s[ i ] );
    fd_mlkem512_mulcache_compute( &s_cache[ i ], &s[ i ] );
  }

  /* Rejection-sample A[9] (row-major: A[3*i + j] = SampleNTT(rho || j || i)) */
  fd_mlkem_poly512_t A[ 9 ];
  for( ulong lane=0UL; lane<8UL; lane++ ) {
    fd_mlkem512_finish_sample_ntt_x8( &A[ lane ], abuf[ lane ], ast, lane );
  }
  fd_mlkem512_finish_sample_ntt_x1( &A[ 8 ], a22_buf, a22_st );

  /* Compute t[i] = A[i] * s + e[i], encode to ek */
  fd_mlkem_poly512_t e;
  fd_mlkem_poly512_t t;
  for( ulong i=0UL; i<3UL; i++ ) {
    fd_mlkem512_cbd_eta2_from_buf( &e, prf_buf[ 3UL + i ] );
    fd_mlkem512_ntt( &e );
    fd_mlkem512_basemul_k3( &t, &A[ 3UL*i ], &A[ 3UL*i + 1UL ], &A[ 3UL*i + 2UL ], s_cache );
    fd_mlkem512_poly_add_reduce_pos( &t, &t, &e );
    fd_mlkem512_tobytes( ek + 384UL * i, &t );
  }
  fd_memcpy( ek + 384UL * 3UL, rho, 32UL );

  fd_memzero_explicit( rho_sigma, sizeof(rho_sigma) );
  fd_memzero_explicit( st1,       sizeof(st1)       );
  fd_memzero_explicit( prf_buf,   sizeof(prf_buf)   );
  fd_memzero_explicit( s,         sizeof(s)         );
  fd_memzero_explicit( s_cache,   sizeof(s_cache)   );
  fd_memzero_explicit( &e,        sizeof(e)         );
  fd_memzero_explicit( &t,        sizeof(t)         );
}

/* Encaps with fused H(ek) + A[0..8] Keccak schedule:
     - Validate ek via fused AVX-512 frombytes + modulus check
     - Pass 1 (3 x8): Lane 0 = H(ek) blks 0..2, Lanes 1..7 = A[0..6] blks 0..2
     - Pass 2 (3 x4): Lane 0 = H(ek) blks 3..5, Lanes 1..2 = A[7..8] blks 0..2
     - Pass 3 (3 x1): H(ek) blks 6..8 -> h
     - Pass 4 (1 x1): G(rand || h) -> kr
     - Pass 5 (1 x8): PRF(r, 0..6) inside kpke_encrypt_with_A
   Total: 4 x8 + 3 x4 + 4 x1 (down from 44 x1). */

int FD_FN_SENSITIVE
fd_mlkem768_encaps( uchar       ct  [ FD_MLKEM768_CT_SZ ],
                    uchar       ss  [ FD_MLKEM768_SHARED_SECRET_SZ ],
                    uchar const ek  [ FD_MLKEM768_EK_SZ ],
                    uchar const rand[ FD_MLKEM768_RAND_SZ ] ) {
  fd_mlkem_poly512_t t[ 3 ];
  uint bad = 0U;
  for( ulong i=0UL; i<3UL; i++ ) {
    bad |= fd_mlkem512_frombytes_check( &t[ i ], ek + 384UL * i );
  }
  if( FD_UNLIKELY( bad ) ) {
    fd_memzero_explicit( ss, FD_MLKEM768_SHARED_SECRET_SZ );
    return FD_MLKEM_ERR_INVAL;
  }

  uchar const * rho  = ek + 384UL * 3UL;
  ulong const   hi80 = 0x8000000000000000UL;

  /* Pass 1: Lane 0 = H(ek) blks 0..2, Lanes 1..7 = A[0][0]..A[2][0] */
  wwv_t st8[ 25 ];
  wwv_t z8 = wwv_zero();
  for( ulong i=0UL; i<4UL; i++ ) {
    ulong rv = FD_LOAD( ulong, rho + 8UL*i );
    ulong hv = FD_LOAD( ulong, ek  + 8UL*i );
    st8[ i ] = wwv( hv, rv, rv, rv, rv, rv, rv, rv );
  }
  st8[ 4 ] = wwv( FD_LOAD( ulong, ek + 32UL ),
                  0x1F0000UL, 0x1F0001UL, 0x1F0002UL, /* A[0][0..2] */
                  0x1F0100UL, 0x1F0101UL, 0x1F0102UL, /* A[1][0..2] */
                  0x1F0200UL );                       /* A[2][0]    */
  for( ulong i=5UL; i<17UL; i++ ) {
    st8[ i ] = wwv_zext_u64( FD_LOAD( ulong, ek + 8UL*i ) );
  }
  for( ulong i=17UL; i<25UL; i++ ) st8[ i ] = z8;
  st8[ 20 ] = wwv( 0UL, hi80, hi80, hi80, hi80, hi80, hi80, hi80 );

  uchar abuf8[ 8 ][ 528 ] WW_ATTR;

  /* Block 0 */
  fd_keccak_f1600_x8( st8 );
  fd_mlkem_x8_extract_168( abuf8, 0UL, st8, 1UL, 8UL );

  /* Block 1: absorb ek[136..271] into lane 0 */
  for( ulong i=0UL; i<17UL; i++ ) {
    st8[ i ] = wwv_xor( st8[ i ], wwv_zext_u64( FD_LOAD( ulong, ek + 136UL + 8UL*i ) ) );
  }
  fd_keccak_f1600_x8( st8 );
  fd_mlkem_x8_extract_168( abuf8, 168UL, st8, 1UL, 8UL );

  /* Block 2: absorb ek[272..407] into lane 0 */
  for( ulong i=0UL; i<17UL; i++ ) {
    st8[ i ] = wwv_xor( st8[ i ], wwv_zext_u64( FD_LOAD( ulong, ek + 272UL + 8UL*i ) ) );
  }
  fd_keccak_f1600_x8( st8 );
  fd_mlkem_x8_extract_168( abuf8, 336UL, st8, 1UL, 8UL );

  /* Pass 2 (4-way YMM): Lane 0 = H(ek) blks 3..5, Lanes 1..2 = A[2][1], A[2][2] */
  ulong h_st[ 25 ];
  fd_keccak_x8_extract_state( h_st, st8, 0UL );

  wv_t st4[ 25 ];
  for( ulong i=0UL; i<4UL; i++ ) {
    ulong hv = h_st[ i ] ^ FD_LOAD( ulong, ek + 408UL + 8UL*i );
    ulong rv = FD_LOAD( ulong, rho + 8UL*i );
    st4[ i ] = wv( hv, rv, rv, 0UL );
  }
  st4[ 4 ] = wv( h_st[ 4 ] ^ FD_LOAD( ulong, ek + 408UL + 32UL ), 0x1F0201UL, 0x1F0202UL, 0UL );
  for( ulong i=5UL; i<17UL; i++ ) {
    st4[ i ] = wv( h_st[ i ] ^ FD_LOAD( ulong, ek + 408UL + 8UL*i ), 0UL, 0UL, 0UL );
  }
  for( ulong i=17UL; i<25UL; i++ ) {
    st4[ i ] = wv( h_st[ i ], 0UL, 0UL, 0UL );
  }
  st4[ 20 ] = wv( h_st[ 20 ], hi80, hi80, 0UL );

  uchar abuf4[ 2 ][ 528 ] WW_ATTR;

  /* Block 3 (A blk 0) */
  fd_keccak_f1600_x4( st4 );
  fd_keccak_x4_extract_168_lane( abuf4[ 0 ] +   0UL, st4, 1UL );
  fd_keccak_x4_extract_168_lane( abuf4[ 1 ] +   0UL, st4, 2UL );

  /* Block 4 (A blk 1): absorb ek[544..679] into lane 0 */
  for( ulong i=0UL; i<17UL; i++ ) {
    st4[ i ] = wv_xor( st4[ i ], wv_zext_u64( FD_LOAD( ulong, ek + 544UL + 8UL*i ) ) );
  }
  fd_keccak_f1600_x4( st4 );
  fd_keccak_x4_extract_168_lane( abuf4[ 0 ] + 168UL, st4, 1UL );
  fd_keccak_x4_extract_168_lane( abuf4[ 1 ] + 168UL, st4, 2UL );

  /* Block 5 (A blk 2): absorb ek[680..815] into lane 0 */
  for( ulong i=0UL; i<17UL; i++ ) {
    st4[ i ] = wv_xor( st4[ i ], wv_zext_u64( FD_LOAD( ulong, ek + 680UL + 8UL*i ) ) );
  }
  fd_keccak_f1600_x4( st4 );
  fd_keccak_x4_extract_168_lane( abuf4[ 0 ] + 336UL, st4, 1UL );
  fd_keccak_x4_extract_168_lane( abuf4[ 1 ] + 336UL, st4, 2UL );

  /* Pass 3: H(ek) final 3 blocks (6, 7, 8) in zero-spill 1-way XMM */
  fd_keccak_x4_extract_state( h_st, st4, 0UL );
  for( ulong i=0UL; i<17UL; i++ ) h_st[ i ] ^= FD_LOAD( ulong, ek + 816UL + 8UL*i );
  fd_keccak_f1600_x1( h_st );
  for( ulong i=0UL; i<17UL; i++ ) h_st[ i ] ^= FD_LOAD( ulong, ek + 952UL + 8UL*i );
  fd_keccak_f1600_x1( h_st );
  /* Block 8: 96 remaining bytes (12 u64s) + 0x06 + ... + 0x80 */
  for( ulong i=0UL; i<12UL; i++ ) h_st[ i ] ^= FD_LOAD( ulong, ek + 1088UL + 8UL*i );
  h_st[ 12 ] ^= 0x06UL;
  h_st[ 16 ] ^= hi80;
  fd_keccak_f1600_x1( h_st );

  uchar h [ 32 ];
  uchar kr[ 64 ];
  fd_memcpy( h, h_st, 32UL );
  fd_mlkem512_g_64( kr, rand, h );

  /* Rejection-sample A[9] */
  fd_mlkem_poly512_t A[ 9 ];
  for( ulong idx=0UL; idx<7UL; idx++ ) {
    fd_mlkem512_finish_sample_ntt_x8( &A[ idx ], abuf8[ idx + 1UL ], st8, idx + 1UL );
  }
  fd_mlkem512_finish_sample_ntt_x4( &A[ 7 ], abuf4[ 0 ], st4, 1UL );
  fd_mlkem512_finish_sample_ntt_x4( &A[ 8 ], abuf4[ 1 ], st4, 2UL );

  fd_mlkem512_kpke_encrypt_with_A( ct, A, t, rand, kr + 32UL );
  fd_memcpy( ss, kr, 32UL );

  fd_memzero_explicit( kr, sizeof(kr) );
  return FD_MLKEM_SUCCESS;
}

/* Decaps directly from seed:
     - G(d || 3) (1 x1)
     - PRF(sigma, 0..5) [lanes 0..5] + A[2][2] blk 0 [lane 6] (1 x8)
     - A[0][0]..A[2][1] blks 0..2 [lanes 0..7] (3 x8)
     - Compute t[0], t[1] -> ek[0..767] (ready BEFORE A[2][2] finishes!)
     - Overlap A[2][2] blks 1..2 [lane 0] + H(ek) blks 0..1 [lane 1]
       + J(z || ct) blks 0..1 [lane 2] in a single 4-way YMM batch (2 x4)
     - Compute t[2] -> finish ek[768..1183]
     - Finish H(ek) + J(z || ct) blks 2..8 in 2-way XMM (7 x2)
     - K-PKE.Decrypt reusing s_cache[0..2] (zero Keccak, zero u_cache)
     - G(m' || h) (1 x1)
     - K-PKE.Encrypt reusing A[0..8] (1 x8, zero SampleNTT)
     - AVX-512 constant-time compare (17 ZMMs = 1088 bytes) and select
   Total Keccak: 5 x8 + 2 x4 + 7 x2 + 2 x1 (down from 88 x1). */

void FD_FN_SENSITIVE
fd_mlkem768_decaps( uchar       ss  [ FD_MLKEM768_SHARED_SECRET_SZ ],
                    uchar const ct  [ FD_MLKEM768_CT_SZ ],
                    uchar const seed[ FD_MLKEM768_SEED_SZ ] ) {
  uchar rho_sigma[ 64 ];
  fd_mlkem512_g_33( rho_sigma, seed, (uchar)FD_MLKEM768_K );
  uchar const * rho   = rho_sigma;
  uchar const * sigma = rho_sigma + 32UL;
  uchar const * z_key = seed + 32UL;
  ulong const   hi80  = 0x8000000000000000UL;

  /* Batch 1: PRF(sigma, 0..5) in lanes 0..5 + A[2][2] blk 0 in lane 6 */
  wwv_t st1[ 25 ];
  wwv_t z8 = wwv_zero();
  for( ulong i=0UL; i<4UL; i++ ) {
    ulong sv = FD_LOAD( ulong, sigma + 8UL*i );
    ulong rv = FD_LOAD( ulong, rho   + 8UL*i );
    st1[ i ] = wwv( sv, sv, sv, sv, sv, sv, rv, 0UL );
  }
  st1[ 4 ] = wwv( 0x1F00UL, 0x1F01UL, 0x1F02UL, 0x1F03UL,
                  0x1F04UL, 0x1F05UL, 0x1F0202UL, 0UL );
  for( ulong i=5UL; i<25UL; i++ ) st1[ i ] = z8;
  st1[ 16 ] = wwv( hi80, hi80, hi80, hi80, hi80, hi80, 0UL, 0UL );
  st1[ 20 ] = wwv( 0UL,  0UL,  0UL,  0UL,  0UL,  0UL,  hi80, 0UL );

  fd_keccak_f1600_x8( st1 );

  uchar prf_buf[ 8 ][ 128 ] WW_ATTR;
  fd_mlkem_x8_extract_128( prf_buf, st1, 6UL );

  ulong a22_st[ 25 ];
  uchar a22_buf[ 528 ] WW_ATTR;
  fd_keccak_x8_extract_state( a22_st, st1, 6UL );
  fd_memcpy( a22_buf, a22_st, 168UL );

  /* Batch 2: A[0][0]..A[2][1] (8 entries) x 3 blocks */
  wwv_t ast[ 25 ];
  for( ulong i=0UL; i<4UL; i++ ) {
    ast[ i ] = wwv_bcast( FD_LOAD( ulong, rho + 8UL*i ) );
  }
  ast[ 4 ] = wwv( 0x1F0000UL, 0x1F0001UL, 0x1F0002UL,
                  0x1F0100UL, 0x1F0101UL, 0x1F0102UL,
                  0x1F0200UL, 0x1F0201UL );
  for( ulong i=5UL; i<25UL; i++ ) ast[ i ] = z8;
  ast[ 20 ] = wwv_bcast( hi80 );

  uchar abuf[ 8 ][ 528 ] WW_ATTR;
  fd_keccak_f1600_x8( ast );
  fd_mlkem_x8_extract_168( abuf,   0UL, ast, 0UL, 8UL );
  fd_keccak_f1600_x8( ast );
  fd_mlkem_x8_extract_168( abuf, 168UL, ast, 0UL, 8UL );
  fd_keccak_f1600_x8( ast );
  fd_mlkem_x8_extract_168( abuf, 336UL, ast, 0UL, 8UL );

  /* Sample s[0..2], NTT, mulcache (reused by both keygen AND decrypt!) */
  fd_mlkem_poly512_t     s      [ 3 ];
  fd_mlkem_mulcache512_t s_cache[ 3 ];
  for( ulong i=0UL; i<3UL; i++ ) {
    fd_mlkem512_cbd_eta2_from_buf( &s[ i ], prf_buf[ i ] );
    fd_mlkem512_ntt( &s[ i ] );
    fd_mlkem512_mulcache_compute( &s_cache[ i ], &s[ i ] );
  }

  /* Rejection-sample A[0..7] */
  fd_mlkem_poly512_t A[ 9 ];
  for( ulong lane=0UL; lane<8UL; lane++ ) {
    fd_mlkem512_finish_sample_ntt_x8( &A[ lane ], abuf[ lane ], ast, lane );
  }

  /* Compute t[0], t[1] -> ek[0..767] so H(ek) blocks 0..1 (ek[0..271])
     can run in parallel with A[2][2] blocks 1..2 and J(z||ct) blocks 0..1 */
  uchar              ek[ FD_MLKEM768_EK_SZ ];
  fd_mlkem_poly512_t t [ 3 ];
  fd_mlkem_poly512_t e;
  for( ulong i=0UL; i<2UL; i++ ) {
    fd_mlkem512_cbd_eta2_from_buf( &e, prf_buf[ 3UL + i ] );
    fd_mlkem512_ntt( &e );
    fd_mlkem512_basemul_k3( &t[ i ], &A[ 3UL*i ], &A[ 3UL*i + 1UL ], &A[ 3UL*i + 2UL ], s_cache );
    fd_mlkem512_poly_add_reduce_pos( &t[ i ], &t[ i ], &e );
    fd_mlkem512_tobytes( ek + 384UL * i, &t[ i ] );
  }

  /* Overlapped 4-way YMM (2 permutations):
       Lane 0: A[2][2] blocks 1, 2
       Lane 1: H(ek) blocks 0, 1 (ek[0..271])
       Lane 2: J(z || ct) blocks 0, 1 (z[0..31] || ct[0..239]) */
  wv_t st4[ 25 ];
  for( ulong i=0UL; i<4UL; i++ ) {
    st4[ i ] = wv( a22_st[ i ],
                   FD_LOAD( ulong, ek    + 8UL*i ),
                   FD_LOAD( ulong, z_key + 8UL*i ),
                   0UL );
  }
  for( ulong i=4UL; i<17UL; i++ ) {
    st4[ i ] = wv( a22_st[ i ],
                   FD_LOAD( ulong, ek + 8UL*i ),
                   FD_LOAD( ulong, ct + 8UL*(i - 4UL) ),
                   0UL );
  }
  for( ulong i=17UL; i<25UL; i++ ) {
    st4[ i ] = wv( a22_st[ i ], 0UL, 0UL, 0UL );
  }

  /* Permutation 0: A[2][2] blk 1, H(ek) blk 0, J(z||ct) blk 0 */
  fd_keccak_f1600_x4( st4 );
  fd_keccak_x4_extract_168_lane( a22_buf + 168UL, st4, 0UL );

  /* Absorb H(ek) blk 1 (ek[136..271]) and J(z||ct) blk 1 (ct[104..239]) */
  for( ulong i=0UL; i<17UL; i++ ) {
    st4[ i ] = wv_xor( st4[ i ], wv( 0UL,
                                     FD_LOAD( ulong, ek + 136UL + 8UL*i ),
                                     FD_LOAD( ulong, ct + 104UL + 8UL*i ),
                                     0UL ) );
  }

  /* Permutation 1: A[2][2] blk 2, H(ek) blk 1, J(z||ct) blk 1 */
  fd_keccak_f1600_x4( st4 );
  fd_keccak_x4_extract_168_lane( a22_buf + 336UL, st4, 0UL );

  /* Finish A[2][2], t[2], ek[768..1183] */
  fd_mlkem512_finish_sample_ntt_x4( &A[ 8 ], a22_buf, st4, 0UL );
  fd_mlkem512_cbd_eta2_from_buf( &e, prf_buf[ 5 ] );
  fd_mlkem512_ntt( &e );
  fd_mlkem512_basemul_k3( &t[ 2 ], &A[ 6 ], &A[ 7 ], &A[ 8 ], s_cache );
  fd_mlkem512_poly_add_reduce_pos( &t[ 2 ], &t[ 2 ], &e );
  fd_mlkem512_tobytes( ek + 384UL * 2UL, &t[ 2 ] );
  fd_memcpy( ek + 384UL * 3UL, rho, 32UL );

  /* Pack lanes 1 (H) and 2 (J) of st4 into 2-way XMM state and finish blks 2..8 */
  vv_t hj_st[ 25 ];
  for( ulong i=0UL; i<25UL; i++ ) {
    hj_st[ i ] = wv_lo_vv( wv_permute( st4[ i ], 1, 2, 0, 0 ) );
  }

  uchar h    [ 32 ];
  uchar k_bar[ 32 ];
  fd_mlkem_h_and_j_x2_finish( h, k_bar, hj_st, ek, ct );

  /* K-PKE.Decrypt reusing s_cache[0..2] (Barrett-reduce u[0..2] after NTT
     so basemul_k3(&w, u[0], u[1], u[2], s_cache) stays strictly in (-q, q)) */
  fd_mlkem_poly512_t u[ 3 ];
  fd_mlkem_poly512_t v;
  fd_mlkem_poly512_t w;
  uchar              m_prime[ 32 ];

  wws_t const vq = wws_bcast( FD_MLKEM_Q );
  for( ulong i=0UL; i<3UL; i++ ) {
    fd_mlkem512_poly_decompress_d10( &u[ i ], ct + i * FD_MLKEM768_DU_SZ );
    fd_mlkem512_ntt( &u[ i ] );
    for( ulong c=0UL; c<8UL; c++ ) {
      wws_st( u[ i ].coeff + 32UL*c, fd_mlkem512_barrett( wws_ld( u[ i ].coeff + 32UL*c ), vq ) );
    }
  }
  fd_mlkem512_basemul_k3( &w, &u[ 0 ], &u[ 1 ], &u[ 2 ], s_cache );
  fd_mlkem512_intt( &w );
  fd_mlkem512_poly_decompress_d4( &v, ct + 3UL * FD_MLKEM768_DU_SZ );
  fd_mlkem512_poly_sub_reduce_pos( &w, &v, &w );
  fd_mlkem512_poly_to_msg( m_prime, &w );

  /* (K', r') = G(m' || h), c' = K-PKE.Encrypt(ek, m', r') reusing A[0..8] */
  uchar kr     [ 64 ];
  uchar c_prime[ FD_MLKEM768_CT_SZ ] WW_ATTR;

  fd_mlkem512_g_64( kr, m_prime, h );
  fd_mlkem512_kpke_encrypt_with_A( c_prime, A, t, m_prime, kr + 32UL );

  /* Constant-time AVX-512 ciphertext comparison (1088 = 17 * 64 bytes) */
  wwv_t diff = wwv_zero();
  for( ulong i=0UL; i<17UL; i++ ) {
    wwv_t a = wwv_ldu( ct      + 64UL*i );
    wwv_t b = wwv_ld ( (ulong const *)(c_prime + 64UL*i) );
    diff = wwv_or( diff, wwv_xor( a, b ) );
  }
  uint neq = (uint)wwv_lnotnot( diff );
  uint fail_bit = (0U - neq) >> 31;
  FD_COMPILER_FORGET( fail_bit );
  uchar mask = (uchar)-(uchar)fail_bit;
  for( ulong i=0UL; i<32UL; i++ ) {
    ss[ i ] = (uchar)(kr[ i ] ^ (mask & (kr[ i ] ^ k_bar[ i ])));
  }

  fd_memzero_explicit( rho_sigma, sizeof(rho_sigma) );
  fd_memzero_explicit( st1,       sizeof(st1)       );
  fd_memzero_explicit( prf_buf,   sizeof(prf_buf)   );
  fd_memzero_explicit( st4,       sizeof(st4)       );
  fd_memzero_explicit( hj_st,     sizeof(hj_st)     );
  fd_memzero_explicit( s,         sizeof(s)         );
  fd_memzero_explicit( s_cache,   sizeof(s_cache)   );
  fd_memzero_explicit( &e,        sizeof(e)         );
  fd_memzero_explicit( u,         sizeof(u)         );
  fd_memzero_explicit( &v,        sizeof(v)         );
  fd_memzero_explicit( &w,        sizeof(w)         );
  fd_memzero_explicit( m_prime,   sizeof(m_prime)   );
  fd_memzero_explicit( kr,        sizeof(kr)        );
  fd_memzero_explicit( k_bar,     sizeof(k_bar)     );
  fd_memzero_explicit( c_prime,   sizeof(c_prime)   );
}

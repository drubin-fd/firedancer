#include "../fd_mlkem_private.h"

#if defined(FD_MLKEM_FORCE_REF)
#include "fd_mlkem_ref.c"
#elif FD_HAS_S2NBIGNUM && FD_HAS_AVX
#include "fd_mlkem_s2n.c"
#else
#include "fd_mlkem_ref.c"
#endif

#ifndef FD_MLKEM_API
#define FD_MLKEM_API(name) fd_mlkem768_##name
#endif

static void FD_FN_SENSITIVE
FD_MLKEM_API(kpke_encrypt)( uchar                 ct  [ FD_MLKEM768_CT_SZ ],
                            fd_mlkem_poly_t const t   [ FD_MLKEM768_K ],
                            uchar const           rho [ 32 ],
                            uchar const           m   [ 32 ],
                            uchar const           r_in[ 32 ] ) {
  fd_mlkem_poly_t     y      [ FD_MLKEM768_K ];
  fd_mlkem_mulcache_t y_cache[ FD_MLKEM768_K ];
  fd_mlkem_poly_t     a_col  [ FD_MLKEM768_K ];
  fd_mlkem_poly_t     u;
  fd_mlkem_poly_t     e1;
  fd_mlkem_poly_t     v;
  fd_mlkem_poly_t     e2;

  for( ulong i=0UL; i<FD_MLKEM768_K; i++ ) {
    fd_mlkem_cbd_eta2( &y[ i ], r_in, (uchar)i );
    fd_mlkem_ntt( &y[ i ] );
    fd_mlkem_mulcache_compute( &y_cache[ i ], &y[ i ] );
  }

  for( ulong i=0UL; i<FD_MLKEM768_K; i++ ) {
    for( ulong j=0UL; j<FD_MLKEM768_K; j++ ) {
      /* A^T[i, j] = A[j, i] = SampleNTT(rho || i || j) */
      fd_mlkem_sample_ntt( &a_col[ j ], rho, (uchar)i, (uchar)j );
    }
    fd_mlkem_basemul_k3( &u, a_col, y, y_cache );
    fd_mlkem_intt( &u );
    fd_mlkem_cbd_eta2( &e1, r_in, (uchar)(FD_MLKEM768_K + i) );
    fd_mlkem_poly_add( &u, &u, &e1 );
    fd_mlkem_reduce( &u );
    fd_mlkem_poly_compress_d10( ct + i * FD_MLKEM768_DU_SZ, &u );
  }

  fd_mlkem_basemul_k3( &v, t, y, y_cache );
  fd_mlkem_intt( &v );
  fd_mlkem_cbd_eta2( &e2, r_in, (uchar)(2UL * FD_MLKEM768_K) );
  fd_mlkem_poly_add( &v, &v, &e2 );
  fd_mlkem_poly_from_msg( &u, m );
  fd_mlkem_poly_add( &v, &v, &u );
  fd_mlkem_reduce( &v );
  fd_mlkem_poly_compress_d4( ct + FD_MLKEM768_K * FD_MLKEM768_DU_SZ, &v );

  fd_memzero_explicit( y,       sizeof(y)       );
  fd_memzero_explicit( y_cache, sizeof(y_cache) );
  fd_memzero_explicit( &u,      sizeof(u)       );
  fd_memzero_explicit( &e1,     sizeof(e1)      );
  fd_memzero_explicit( &v,      sizeof(v)       );
  fd_memzero_explicit( &e2,     sizeof(e2)      );
}

static void FD_FN_SENSITIVE
FD_MLKEM_API(keygen_internal)( uchar           ek_out[ FD_MLKEM768_EK_SZ ],
                               fd_mlkem_poly_t s_out [ FD_MLKEM768_K ],
                               fd_mlkem_poly_t t_out [ FD_MLKEM768_K ],
                               uchar const     d     [ 32 ] ) {
  uchar               rho_sigma[ 64 ];
  uchar const *       rho   = rho_sigma;
  uchar const *       sigma = rho_sigma + 32UL;
  fd_mlkem_poly_t     s      [ FD_MLKEM768_K ];
  fd_mlkem_mulcache_t s_cache[ FD_MLKEM768_K ];
  fd_mlkem_poly_t     a_row  [ FD_MLKEM768_K ];
  fd_mlkem_poly_t     e;
  fd_mlkem_poly_t     t;

  fd_mlkem_g_33( rho_sigma, d, (uchar)FD_MLKEM768_K );

  for( ulong i=0UL; i<FD_MLKEM768_K; i++ ) {
    fd_mlkem_cbd_eta2( &s[ i ], sigma, (uchar)i );
    fd_mlkem_ntt( &s[ i ] );
    fd_mlkem_mulcache_compute( &s_cache[ i ], &s[ i ] );
  }

  for( ulong i=0UL; i<FD_MLKEM768_K; i++ ) {
    fd_mlkem_cbd_eta2( &e, sigma, (uchar)(FD_MLKEM768_K + i) );
    fd_mlkem_ntt( &e );
    for( ulong j=0UL; j<FD_MLKEM768_K; j++ ) {
      /* A[i, j] = SampleNTT(rho || j || i) */
      fd_mlkem_sample_ntt( &a_row[ j ], rho, (uchar)j, (uchar)i );
    }
    fd_mlkem_basemul_k3( &t, a_row, s, s_cache );
    fd_mlkem_tomont( &t );
    fd_mlkem_poly_add( &t, &t, &e );
    fd_mlkem_reduce( &t );
    fd_mlkem_tobytes( ek_out + 384UL * i, &t );
    if( t_out ) t_out[ i ] = t;
  }
  fd_memcpy( ek_out + 384UL * FD_MLKEM768_K, rho, 32UL );

  if( s_out ) {
    for( ulong i=0UL; i<FD_MLKEM768_K; i++ ) {
      fd_mlkem_reduce( &s[ i ] );
      s_out[ i ] = s[ i ];
    }
  }

  fd_memzero_explicit( rho_sigma, sizeof(rho_sigma) );
  fd_memzero_explicit( s,         sizeof(s)         );
  fd_memzero_explicit( s_cache,   sizeof(s_cache)   );
  fd_memzero_explicit( &e,        sizeof(e)         );
  fd_memzero_explicit( &t,        sizeof(t)         );
}

void FD_FN_SENSITIVE
FD_MLKEM_API(keygen)( uchar       ek  [ FD_MLKEM768_EK_SZ ],
                      uchar const seed[ FD_MLKEM768_SEED_SZ ] ) {
  FD_MLKEM_API(keygen_internal)( ek, NULL, NULL, seed );
}

int FD_FN_SENSITIVE
FD_MLKEM_API(encaps)( uchar       ct  [ FD_MLKEM768_CT_SZ ],
                      uchar       ss  [ FD_MLKEM768_SHARED_SECRET_SZ ],
                      uchar const ek  [ FD_MLKEM768_EK_SZ ],
                      uchar const rand[ FD_MLKEM768_RAND_SZ ] ) {
  fd_mlkem_poly_t t[ FD_MLKEM768_K ];
  uint bad = 0U;
  for( ulong i=0UL; i<FD_MLKEM768_K; i++ ) {
    fd_mlkem_frombytes( &t[ i ], ek + 384UL * i );
    bad |= fd_mlkem_poly_check_mod_q( &t[ i ] );
  }
  if( FD_UNLIKELY( bad ) ) {
    fd_memzero_explicit( ss, FD_MLKEM768_SHARED_SECRET_SZ );
    return FD_MLKEM_ERR_INVAL;
  }

  uchar h [ 32 ];
  uchar kr[ 64 ];
  fd_mlkem_sha3_256( h, ek, FD_MLKEM768_EK_SZ );
  fd_mlkem_g_64( kr, rand, h );

  FD_MLKEM_API(kpke_encrypt)( ct, t, ek + 384UL * FD_MLKEM768_K, rand, kr + 32UL );
  fd_memcpy( ss, kr, 32UL );

  fd_memzero_explicit( kr, sizeof(kr) );
  return FD_MLKEM_SUCCESS;
}

void FD_FN_SENSITIVE
FD_MLKEM_API(decaps)( uchar       ss  [ FD_MLKEM768_SHARED_SECRET_SZ ],
                      uchar const ct  [ FD_MLKEM768_CT_SZ ],
                      uchar const seed[ FD_MLKEM768_SEED_SZ ] ) {
  uchar           ek[ FD_MLKEM768_EK_SZ ];
  fd_mlkem_poly_t s [ FD_MLKEM768_K ];
  fd_mlkem_poly_t t [ FD_MLKEM768_K ];
  uchar           h [ 32 ];

  FD_MLKEM_API(keygen_internal)( ek, s, t, seed );
  fd_mlkem_sha3_256( h, ek, FD_MLKEM768_EK_SZ );

  /* K-PKE.Decrypt */
  fd_mlkem_poly_t     u      [ FD_MLKEM768_K ];
  fd_mlkem_mulcache_t u_cache[ FD_MLKEM768_K ];
  fd_mlkem_poly_t     v;
  fd_mlkem_poly_t     w;
  uchar               m_prime[ 32 ];

  for( ulong i=0UL; i<FD_MLKEM768_K; i++ ) {
    fd_mlkem_poly_decompress_d10( &u[ i ], ct + i * FD_MLKEM768_DU_SZ );
    fd_mlkem_ntt( &u[ i ] );
    fd_mlkem_mulcache_compute( &u_cache[ i ], &u[ i ] );
  }
  fd_mlkem_basemul_k3( &w, s, u, u_cache );
  fd_mlkem_intt( &w );
  fd_mlkem_poly_decompress_d4( &v, ct + FD_MLKEM768_K * FD_MLKEM768_DU_SZ );
  fd_mlkem_poly_sub( &w, &v, &w );
  fd_mlkem_reduce( &w );
  fd_mlkem_poly_to_msg( m_prime, &w );

  /* (K', r') = G(m' || h), K_bar = J(z || c), c' = K-PKE.Encrypt(ek, m', r') */
  uchar kr     [ 64 ];
  uchar k_bar  [ 32 ];
  uchar c_prime[ FD_MLKEM768_CT_SZ ];

  fd_mlkem_g_64( kr, m_prime, h );
  fd_mlkem_j( k_bar, seed + 32UL, ct, FD_MLKEM768_CT_SZ );
  FD_MLKEM_API(kpke_encrypt)( c_prime, t, ek + 384UL * FD_MLKEM768_K, m_prime, kr + 32UL );

  /* Constant-time implicit rejection */
  uint diff = 0U;
  for( ulong i=0UL; i<FD_MLKEM768_CT_SZ; i++ ) diff |= (uint)(ct[ i ] ^ c_prime[ i ]);
  uint fail_bit = (0U - diff) >> 31;
  FD_COMPILER_FORGET( fail_bit );
  uchar mask = (uchar)-(uchar)fail_bit;
  for( ulong i=0UL; i<32UL; i++ ) {
    ss[ i ] = (uchar)(kr[ i ] ^ (mask & (kr[ i ] ^ k_bar[ i ])));
  }

  fd_memzero_explicit( s,       sizeof(s)       );
  fd_memzero_explicit( u,       sizeof(u)       );
  fd_memzero_explicit( u_cache, sizeof(u_cache) );
  fd_memzero_explicit( &v,      sizeof(v)       );
  fd_memzero_explicit( &w,      sizeof(w)       );
  fd_memzero_explicit( m_prime, sizeof(m_prime) );
  fd_memzero_explicit( kr,      sizeof(kr)      );
  fd_memzero_explicit( k_bar,   sizeof(k_bar)   );
  fd_memzero_explicit( c_prime, sizeof(c_prime) );
}

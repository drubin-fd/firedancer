#include "../fd_mldsa_private.h"

#if defined(FD_MLDSA_FORCE_REF)
#include "fd_mldsa_ref.c"
#else
#include "fd_mldsa_ref.c"
#endif

#ifndef FD_MLDSA_API
#define FD_MLDSA_API(name) fd_mldsa44_##name
#endif

/* FIPS 204 Algorithm 6: ML-DSA.KeyGen_internal(xi) */

void FD_FN_SENSITIVE
FD_MLDSA_API(keygen)( uchar       pk  [ FD_MLDSA44_PK_SZ ],
                      uchar       sk  [ FD_MLDSA44_SK_SZ ],
                      uchar const seed[ FD_MLDSA44_SEED_SZ ] ) {
  /* (rho, rho', K) = H(xi || k || l, 128) */
  uchar seed_dom[ 34 ];
  uchar expanded[ 128 ];
  fd_memcpy( seed_dom, seed, 32UL );
  seed_dom[ 32 ] = (uchar)FD_MLDSA44_K;
  seed_dom[ 33 ] = (uchar)FD_MLDSA44_L;
  fd_shake256_oneshot( expanded, sizeof(expanded), seed_dom, sizeof(seed_dom) );

  uchar const * rho       = expanded;
  uchar const * rho_prime = expanded + 32UL;
  uchar const * key_k     = expanded + 96UL;

  /* ExpandS: s1[0..3], s2[0..3] */
  fd_mldsa_poly_t s1    [ FD_MLDSA44_L ];
  fd_mldsa_poly_t s1_hat[ FD_MLDSA44_L ];
  fd_mldsa_poly_t s2    [ FD_MLDSA44_K ];
  for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) {
    fd_mldsa_ref_rej_bounded_poly( &s1[ i ], rho_prime, (ushort)i );
    s1_hat[ i ] = s1[ i ];
    fd_mldsa_ref_ntt( &s1_hat[ i ] );
  }
  for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
    fd_mldsa_ref_rej_bounded_poly( &s2[ i ], rho_prime, (ushort)(FD_MLDSA44_L + i) );
  }

  /* Pack rho into pk and sk, K into sk, s1 and s2 into sk */
  fd_memcpy( pk,        rho,   32UL );
  fd_memcpy( sk,        rho,   32UL );
  fd_memcpy( sk + 32UL, key_k, 32UL );
  for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) {
    fd_mldsa_polyeta_pack( sk + 128UL + i * FD_MLDSA44_POLYETA_PACKED_SZ, &s1[ i ] );
  }
  for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
    fd_mldsa_polyeta_pack( sk + 512UL + i * FD_MLDSA44_POLYETA_PACKED_SZ, &s2[ i ] );
  }

  /* Compute t = NTT^{-1}(A_hat * s1_hat) + s2, Power2Round -> t1 (pk), t0 (sk) */
  fd_mldsa_poly_t a_row[ FD_MLDSA44_L ];
  fd_mldsa_poly_t t, t1, t0;
  for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
    for( ulong j=0UL; j<FD_MLDSA44_L; j++ ) {
      fd_mldsa_ref_rej_ntt_poly( &a_row[ j ], rho, (uchar)j, (uchar)i );
    }
    fd_mldsa_ref_pointwise_acc_l4( &t, a_row, s1_hat );
    fd_mldsa_ref_intt( &t );
    fd_mldsa_ref_poly_add( &t, &t, &s2[ i ] );
    fd_mldsa_ref_poly_cmod_q( &t );
    for( ulong n=0UL; n<256UL; n++ ) {
      t1.coeff[ n ] = fd_mldsa_power2round( &t0.coeff[ n ], t.coeff[ n ] );
    }
    fd_mldsa_polyt1_pack( pk +  32UL + i * FD_MLDSA44_POLYT1_PACKED_SZ, &t1 );
    fd_mldsa_polyt0_pack( sk + 896UL + i * FD_MLDSA44_POLYT0_PACKED_SZ, &t0 );
  }

  /* tr = H(pk, 64) stored at sk[64..127] */
  fd_shake256_oneshot( sk + 64UL, 64UL, pk, FD_MLDSA44_PK_SZ );

  fd_memzero_explicit( seed_dom, sizeof(seed_dom) );
  fd_memzero_explicit( expanded, sizeof(expanded) );
  fd_memzero_explicit( s1,       sizeof(s1)       );
  fd_memzero_explicit( s1_hat,   sizeof(s1_hat)   );
  fd_memzero_explicit( s2,       sizeof(s2)       );
  fd_memzero_explicit( &t,       sizeof(t)        );
  fd_memzero_explicit( &t0,      sizeof(t0)       );
}

/* Shared core for FIPS 204 Algorithm 7 (Sign_internal) and Algorithm 2 (Sign):
   absorbs tr || hdr || ctx || msg to form mu. */

static void FD_FN_SENSITIVE
FD_MLDSA_API(sign_core)( uchar         sig[ FD_MLDSA44_SIG_SZ ],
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

  /* Decode s1, s2, t0 and transform to NTT domain */
  fd_mldsa_poly_t s1_hat[ FD_MLDSA44_L ];
  fd_mldsa_poly_t s2_hat[ FD_MLDSA44_K ];
  fd_mldsa_poly_t t0_hat[ FD_MLDSA44_K ];
  for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) {
    fd_mldsa_polyeta_unpack( &s1_hat[ i ], sk + 128UL + i * FD_MLDSA44_POLYETA_PACKED_SZ );
    fd_mldsa_ref_ntt( &s1_hat[ i ] );
  }
  for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
    fd_mldsa_polyeta_unpack( &s2_hat[ i ], sk + 512UL + i * FD_MLDSA44_POLYETA_PACKED_SZ );
    fd_mldsa_ref_ntt( &s2_hat[ i ] );
    fd_mldsa_polyt0_unpack(  &t0_hat[ i ], sk + 896UL + i * FD_MLDSA44_POLYT0_PACKED_SZ );
    fd_mldsa_ref_ntt( &t0_hat[ i ] );
  }

  /* ExpandA(rho): 4x4 matrix of NTT polynomials */
  fd_mldsa_poly_t mat[ FD_MLDSA44_K ][ FD_MLDSA44_L ];
  for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
    for( ulong j=0UL; j<FD_MLDSA44_L; j++ ) {
      fd_mldsa_ref_rej_ntt_poly( &mat[ i ][ j ], rho, (uchar)j, (uchar)i );
    }
  }

  /* mu = SHAKE256(tr || M', 64) */
  uchar mu[ 64 ];
  fd_shake_t sh;
  fd_shake256_init( &sh );
  fd_shake_absorb( &sh, tr,  64UL   );
  fd_shake_absorb( &sh, hdr, hdr_sz );
  fd_shake_absorb( &sh, ctx, ctx_sz );
  fd_shake_absorb( &sh, msg, msg_sz );
  fd_shake_fini_shake( &sh );
  fd_shake_squeeze( &sh, mu, 64UL );

  /* rho'' = SHAKE256(K || rnd || mu, 64) */
  uchar rho_pp[ 64 ];
  uchar zero_rnd[ 32 ] = {0};
  uchar const * rnd_use = rnd ? rnd : zero_rnd;
  fd_shake256_init( &sh );
  fd_shake_absorb( &sh, key_k,   32UL );
  fd_shake_absorb( &sh, rnd_use, 32UL );
  fd_shake_absorb( &sh, mu,      64UL );
  fd_shake_fini_shake( &sh );
  fd_shake_squeeze( &sh, rho_pp, 64UL );

  /* Rejection-sampling signing loop */
  fd_mldsa_poly_t y    [ FD_MLDSA44_L ];
  fd_mldsa_poly_t y_hat[ FD_MLDSA44_L ];
  fd_mldsa_poly_t z    [ FD_MLDSA44_L ];
  fd_mldsa_poly_t w1   [ FD_MLDSA44_K ];
  fd_mldsa_poly_t w0   [ FD_MLDSA44_K ];
  fd_mldsa_poly_t h    [ FD_MLDSA44_K ];
  fd_mldsa_poly_t c_hat, tmp;
  uchar w1_bytes[ FD_MLDSA44_K * FD_MLDSA44_POLYW1_PACKED_SZ ];
  uchar c_tilde [ FD_MLDSA44_CTILDE_SZ ];

  ushort kappa = 0U;
  for(;;) {
    /* y = ExpandMask(rho'', kappa) */
    for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) {
      fd_mldsa_ref_expand_mask_poly( &y[ i ], rho_pp, (ushort)(kappa + (ushort)i) );
      y_hat[ i ] = y[ i ];
      fd_mldsa_ref_ntt( &y_hat[ i ] );
    }
    kappa = (ushort)(kappa + (ushort)FD_MLDSA44_L);

    /* w = NTT^{-1}(A_hat * y_hat), Decompose -> (w1, w0), encode w1 */
    for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
      fd_mldsa_ref_pointwise_acc_l4( &tmp, mat[ i ], y_hat );
      fd_mldsa_ref_intt( &tmp );
      for( ulong n=0UL; n<256UL; n++ ) {
        w1[ i ].coeff[ n ] = fd_mldsa_decompose( &w0[ i ].coeff[ n ], tmp.coeff[ n ] );
      }
      fd_mldsa_polyw1_pack( w1_bytes + i * FD_MLDSA44_POLYW1_PACKED_SZ, &w1[ i ] );
    }

    /* c_tilde = SHAKE256(mu || w1_bytes, 32), c = SampleInBall(c_tilde) */
    fd_shake256_init( &sh );
    fd_shake_absorb( &sh, mu,       64UL             );
    fd_shake_absorb( &sh, w1_bytes, sizeof(w1_bytes) );
    fd_shake_fini_shake( &sh );
    fd_shake_squeeze( &sh, c_tilde, FD_MLDSA44_CTILDE_SZ );

    fd_mldsa_ref_sample_in_ball( &c_hat, c_tilde );
    fd_mldsa_ref_ntt( &c_hat );

    /* z = y + NTT^{-1}(c_hat * s1_hat); check ||z||_inf < gamma1 - beta */
    uint bad_z = 0U;
    for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) {
      fd_mldsa_ref_pointwise_mul( &tmp, &c_hat, &s1_hat[ i ] );
      fd_mldsa_ref_intt( &tmp );
      fd_mldsa_ref_poly_center_q( &tmp );
      fd_mldsa_ref_poly_add( &z[ i ], &y[ i ], &tmp );
      bad_z |= fd_mldsa_poly_chknorm( &z[ i ], FD_MLDSA44_GAMMA1 - FD_MLDSA44_BETA );
    }
    if( bad_z ) continue;

    /* r0 = w0 - NTT^{-1}(c_hat * s2_hat); check ||r0||_inf < gamma2 - beta */
    uint bad_r0 = 0U;
    for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
      fd_mldsa_ref_pointwise_mul( &tmp, &c_hat, &s2_hat[ i ] );
      fd_mldsa_ref_intt( &tmp );
      fd_mldsa_ref_poly_center_q( &tmp );
      fd_mldsa_ref_poly_sub( &w0[ i ], &w0[ i ], &tmp );
      bad_r0 |= fd_mldsa_poly_chknorm( &w0[ i ], FD_MLDSA44_GAMMA2 - FD_MLDSA44_BETA );
    }
    if( bad_r0 ) continue;

    /* ct0 = NTT^{-1}(c_hat * t0_hat); check ||ct0||_inf < gamma2;
       h = MakeHint(w0 + ct0, w1); check weight(h) <= omega */
    uint  bad_ct0 = 0U;
    ulong nhints  = 0UL;
    for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
      fd_mldsa_ref_pointwise_mul( &tmp, &c_hat, &t0_hat[ i ] );
      fd_mldsa_ref_intt( &tmp );
      fd_mldsa_ref_poly_center_q( &tmp );
      bad_ct0 |= fd_mldsa_poly_chknorm( &tmp, FD_MLDSA44_GAMMA2 );
      for( ulong n=0UL; n<256UL; n++ ) {
        uint hb = fd_mldsa_make_hint( w0[ i ].coeff[ n ] + tmp.coeff[ n ], w1[ i ].coeff[ n ] );
        h[ i ].coeff[ n ] = (int)hb;
        nhints += (ulong)hb;
      }
    }
    if( bad_ct0 || nhints > FD_MLDSA44_OMEGA ) continue;

    /* Encode signature: c_tilde || z || h */
    fd_memcpy( sig, c_tilde, FD_MLDSA44_CTILDE_SZ );
    for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) {
      fd_mldsa_polyz_pack( sig + 32UL + i * FD_MLDSA44_POLYZ_PACKED_SZ, &z[ i ] );
    }
    fd_mldsa_hint_pack( sig + 32UL + FD_MLDSA44_L * FD_MLDSA44_POLYZ_PACKED_SZ, h );
    break;
  }

  fd_shake_zero( &sh );
  fd_memzero_explicit( s1_hat, sizeof(s1_hat) );
  fd_memzero_explicit( s2_hat, sizeof(s2_hat) );
  fd_memzero_explicit( t0_hat, sizeof(t0_hat) );
  fd_memzero_explicit( mu,     sizeof(mu)     );
  fd_memzero_explicit( rho_pp, sizeof(rho_pp) );
  fd_memzero_explicit( y,      sizeof(y)      );
  fd_memzero_explicit( y_hat,  sizeof(y_hat)  );
  fd_memzero_explicit( z,      sizeof(z)      );
  fd_memzero_explicit( w0,     sizeof(w0)     );
  fd_memzero_explicit( &tmp,   sizeof(tmp)    );
}

/* Shared core for FIPS 204 Algorithm 8 (Verify_internal) and Algorithm 3 (Verify). */

static int
FD_MLDSA_API(verify_core)( uchar const   sig[ FD_MLDSA44_SIG_SZ ],
                           uchar const * hdr,
                           ulong         hdr_sz,
                           uchar const * ctx,
                           ulong         ctx_sz,
                           uchar const * msg,
                           ulong         msg_sz,
                           uchar const   pk [ FD_MLDSA44_PK_SZ ] ) {
  uchar const * rho     = pk;
  uchar const * c_tilde = sig;

  /* Unpack z and validate ||z||_inf < gamma1 - beta */
  fd_mldsa_poly_t z[ FD_MLDSA44_L ];
  for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) {
    fd_mldsa_polyz_unpack( &z[ i ], sig + 32UL + i * FD_MLDSA44_POLYZ_PACKED_SZ );
    if( FD_UNLIKELY( fd_mldsa_poly_chknorm( &z[ i ], FD_MLDSA44_GAMMA1 - FD_MLDSA44_BETA ) ) ) {
      return FD_MLDSA_ERR_SIG;
    }
  }

  /* Unpack hints with strict FIPS 204 Algorithm 21 validation */
  fd_mldsa_poly_t h[ FD_MLDSA44_K ];
  if( FD_UNLIKELY( fd_mldsa_hint_unpack( h, sig + 32UL + FD_MLDSA44_L * FD_MLDSA44_POLYZ_PACKED_SZ ) ) ) {
    return FD_MLDSA_ERR_SIG;
  }

  /* tr = SHAKE256(pk, 64), mu = SHAKE256(tr || M', 64) */
  uchar tr[ 64 ];
  uchar mu[ 64 ];
  fd_shake256_oneshot( tr, 64UL, pk, FD_MLDSA44_PK_SZ );
  fd_shake_t sh;
  fd_shake256_init( &sh );
  fd_shake_absorb( &sh, tr,  64UL   );
  fd_shake_absorb( &sh, hdr, hdr_sz );
  fd_shake_absorb( &sh, ctx, ctx_sz );
  fd_shake_absorb( &sh, msg, msg_sz );
  fd_shake_fini_shake( &sh );
  fd_shake_squeeze( &sh, mu, 64UL );

  /* c_hat = NTT(SampleInBall(c_tilde)), z_hat = NTT(z) */
  fd_mldsa_poly_t c_hat;
  fd_mldsa_ref_sample_in_ball( &c_hat, c_tilde );
  fd_mldsa_ref_ntt( &c_hat );
  for( ulong i=0UL; i<FD_MLDSA44_L; i++ ) fd_mldsa_ref_ntt( &z[ i ] );

  /* For each row i: w'_approx = NTT^{-1}(A_hat[i]*z_hat - c_hat*NTT(t1[i]*2^d)),
     w1'[i] = UseHint(h[i], w'_approx), pack w1'[i] */
  fd_mldsa_poly_t a_row[ FD_MLDSA44_L ];
  fd_mldsa_poly_t t1, w_approx, w1_p;
  uchar w1_bytes[ FD_MLDSA44_K * FD_MLDSA44_POLYW1_PACKED_SZ ];
  for( ulong i=0UL; i<FD_MLDSA44_K; i++ ) {
    for( ulong j=0UL; j<FD_MLDSA44_L; j++ ) {
      fd_mldsa_ref_rej_ntt_poly( &a_row[ j ], rho, (uchar)j, (uchar)i );
    }
    fd_mldsa_ref_pointwise_acc_l4( &w_approx, a_row, z );

    fd_mldsa_polyt1_unpack( &t1, pk + 32UL + i * FD_MLDSA44_POLYT1_PACKED_SZ );
    fd_mldsa_ref_poly_shiftl( &t1 );
    fd_mldsa_ref_ntt( &t1 );
    fd_mldsa_ref_pointwise_mul( &t1, &c_hat, &t1 );

    fd_mldsa_ref_poly_sub( &w_approx, &w_approx, &t1 );
    fd_mldsa_ref_intt( &w_approx );

    for( ulong n=0UL; n<256UL; n++ ) {
      w1_p.coeff[ n ] = fd_mldsa_use_hint( w_approx.coeff[ n ], (uint)h[ i ].coeff[ n ] );
    }
    fd_mldsa_polyw1_pack( w1_bytes + i * FD_MLDSA44_POLYW1_PACKED_SZ, &w1_p );
  }

  /* c_tilde' = SHAKE256(mu || w1_bytes, 32) */
  uchar c_tilde_p[ FD_MLDSA44_CTILDE_SZ ];
  fd_shake256_init( &sh );
  fd_shake_absorb( &sh, mu,       64UL             );
  fd_shake_absorb( &sh, w1_bytes, sizeof(w1_bytes) );
  fd_shake_fini_shake( &sh );
  fd_shake_squeeze( &sh, c_tilde_p, FD_MLDSA44_CTILDE_SZ );

  return fd_memeq( c_tilde, c_tilde_p, FD_MLDSA44_CTILDE_SZ ) ? FD_MLDSA_SUCCESS : FD_MLDSA_ERR_SIG;
}

void FD_FN_SENSITIVE
FD_MLDSA_API(sign_internal)( uchar         sig[ FD_MLDSA44_SIG_SZ ],
                             uchar const * msg,
                             ulong         msg_sz,
                             uchar const   sk [ FD_MLDSA44_SK_SZ ],
                             uchar const   rnd[ FD_MLDSA44_RND_SZ ] ) {
  FD_MLDSA_API(sign_core)( sig, NULL, 0UL, NULL, 0UL, msg, msg_sz, sk, rnd );
}

int
FD_MLDSA_API(verify_internal)( uchar const   sig[ FD_MLDSA44_SIG_SZ ],
                               uchar const * msg,
                               ulong         msg_sz,
                               uchar const   pk [ FD_MLDSA44_PK_SZ ] ) {
  return FD_MLDSA_API(verify_core)( sig, NULL, 0UL, NULL, 0UL, msg, msg_sz, pk );
}

int FD_FN_SENSITIVE
FD_MLDSA_API(sign)( uchar         sig[ FD_MLDSA44_SIG_SZ ],
                    uchar const * msg,
                    ulong         msg_sz,
                    uchar const * ctx,
                    ulong         ctx_sz,
                    uchar const   sk [ FD_MLDSA44_SK_SZ ],
                    uchar const   rnd[ FD_MLDSA44_RND_SZ ] ) {
  if( FD_UNLIKELY( ctx_sz > FD_MLDSA44_CTX_MAX_SZ ) ) return FD_MLDSA_ERR_INVAL;
  uchar hdr[ 2 ] = { 0, (uchar)ctx_sz };
  FD_MLDSA_API(sign_core)( sig, hdr, 2UL, ctx, ctx_sz, msg, msg_sz, sk, rnd );
  return FD_MLDSA_SUCCESS;
}

int
FD_MLDSA_API(verify)( uchar const   sig[ FD_MLDSA44_SIG_SZ ],
                      uchar const * msg,
                      ulong         msg_sz,
                      uchar const * ctx,
                      ulong         ctx_sz,
                      uchar const   pk [ FD_MLDSA44_PK_SZ ] ) {
  if( FD_UNLIKELY( ctx_sz > FD_MLDSA44_CTX_MAX_SZ ) ) return FD_MLDSA_ERR_INVAL;
  uchar hdr[ 2 ] = { 0, (uchar)ctx_sz };
  return FD_MLDSA_API(verify_core)( sig, hdr, 2UL, ctx, ctx_sz, msg, msg_sz, pk );
}

#include "../fd_ballet.h"
#include "fd_mldsa.h"

/* Instantiate the portable reference implementation under ref_mldsa44_*
   so unit tests always verify the active backend (AVX-512 on x86-64)
   and the portable reference implementation side-by-side. */

#define FD_MLDSA_FORCE_REF
#define FD_MLDSA_API(name) ref_mldsa44_##name
#include "ref/fd_mldsa.c"
#undef FD_MLDSA_API
#undef FD_MLDSA_FORCE_REF

#include "test_mldsa_kat.c"

/* End-to-end keygen + deterministic pure sign + verify KATs verified
   against OpenSSL 3.5.9 ML-DSA-44. */

static uchar const ossl_seq_pk_h[ 32 ] = {
  0x32,0x9a,0x07,0xb1,0xfa,0xbb,0x48,0xf5,0x2a,0x30,0x9f,0x11,0xa1,0x89,0x8f,0x84,
  0x8e,0x23,0x22,0xff,0xe6,0x23,0xec,0x81,0x0d,0xb3,0xbe,0xe3,0x36,0x85,0x85,0x4a
};
static uchar const ossl_seq_sk_h[ 32 ] = {
  0xea,0xa4,0xbd,0x0a,0x70,0x64,0xe1,0xae,0xf9,0x62,0x3b,0xfa,0x4c,0x02,0x09,0xa9,
  0x88,0x84,0xf0,0x85,0x58,0xbb,0xe9,0x34,0xda,0xef,0xb1,0x6a,0x04,0x9b,0xa2,0x8a
};
static uchar const ossl_seq_sig_h[ 32 ] = {
  0x01,0x87,0x5f,0xa0,0x38,0x1b,0x28,0x20,0x5c,0x00,0x02,0x6e,0x67,0x8b,0x7b,0xeb,
  0x6e,0x75,0x0f,0xce,0x4c,0x15,0xee,0x35,0x61,0xac,0x5c,0x1b,0x49,0x0d,0xec,0x65
};

static uchar const ossl_zero_pk_h[ 32 ] = {
  0xe6,0xbc,0x38,0xa1,0xc3,0x5f,0x8c,0xf0,0x8e,0x44,0x09,0x24,0xc9,0x03,0x71,0x97,
  0xbb,0x87,0xfd,0xc4,0x64,0x6b,0x86,0xda,0x5a,0x05,0x89,0xa3,0x26,0xcc,0x0c,0x0d
};
static uchar const ossl_zero_sk_h[ 32 ] = {
  0x78,0x5d,0x24,0x56,0x29,0x2e,0x50,0x35,0x4a,0x5a,0xc9,0x4f,0x8c,0x98,0x90,0x37,
  0x54,0xf7,0xb6,0xaf,0xb7,0x7b,0x61,0xc0,0xc5,0xc1,0xc0,0x90,0xf7,0x8c,0xba,0xc0
};
static uchar const ossl_zero_sig_h[ 32 ] = {
  0xc3,0x76,0x07,0x1e,0x74,0x8a,0xc8,0xba,0x8b,0x22,0x08,0x3d,0x4c,0x42,0xdf,0x02,
  0x27,0x24,0xed,0x61,0xfc,0xe2,0x52,0x68,0xb6,0xb8,0x3e,0x0e,0x1c,0x13,0x6b,0xe5
};

static void
test_mldsa44_kats( void ) {
  uchar pk[ FD_MLDSA44_PK_SZ ], pk_ref[ FD_MLDSA44_PK_SZ ];
  uchar sk[ FD_MLDSA44_SK_SZ ], sk_ref[ FD_MLDSA44_SK_SZ ];
  uchar sig[ FD_MLDSA44_SIG_SZ ], sig_ref[ FD_MLDSA44_SIG_SZ ];
  uchar digest[ 32 ];

  /* NIST ACVP keyGen KATs */
  for( ulong i=0UL; i<sizeof(acvp_kg_vecs)/sizeof(acvp_kg_vecs[0]); i++ ) {
    fd_mldsa44_keygen( pk, sk, acvp_kg_vecs[ i ].seed );
    ref_mldsa44_keygen( pk_ref, sk_ref, acvp_kg_vecs[ i ].seed );
    FD_TEST( 0==memcmp( pk, pk_ref, sizeof(pk) ) );
    FD_TEST( 0==memcmp( sk, sk_ref, sizeof(sk) ) );

    fd_shake256_oneshot( digest, 32UL, pk, sizeof(pk) );
    FD_TEST( 0==memcmp( digest, acvp_kg_vecs[ i ].pk_h, 32UL ) );
    fd_shake256_oneshot( digest, 32UL, sk, sizeof(sk) );
    FD_TEST( 0==memcmp( digest, acvp_kg_vecs[ i ].sk_h, 32UL ) );
  }

  /* NIST ACVP sigGen KATs (external det/hedged + internal det/hedged) */
  for( ulong i=0UL; i<sizeof(acvp_sg_vecs)/sizeof(acvp_sg_vecs[0]); i++ ) {
    fd_mldsa44_acvp_sg_t const * v = &acvp_sg_vecs[ i ];
    if( v->is_ext ) {
      FD_TEST( fd_mldsa44_sign( sig, v->msg, v->msg_sz, v->ctx, v->ctx_sz, v->sk, v->rnd )==FD_MLDSA_SUCCESS );
      FD_TEST( ref_mldsa44_sign( sig_ref, v->msg, v->msg_sz, v->ctx, v->ctx_sz, v->sk, v->rnd )==FD_MLDSA_SUCCESS );
      FD_TEST( fd_mldsa44_verify( sig, v->msg, v->msg_sz, v->ctx, v->ctx_sz, v->pk )==FD_MLDSA_SUCCESS );
      FD_TEST( ref_mldsa44_verify( sig_ref, v->msg, v->msg_sz, v->ctx, v->ctx_sz, v->pk )==FD_MLDSA_SUCCESS );
    } else {
      fd_mldsa44_sign_internal( sig, v->msg, v->msg_sz, v->sk, v->rnd );
      ref_mldsa44_sign_internal( sig_ref, v->msg, v->msg_sz, v->sk, v->rnd );
      FD_TEST( fd_mldsa44_verify_internal( sig, v->msg, v->msg_sz, v->pk )==FD_MLDSA_SUCCESS );
      FD_TEST( ref_mldsa44_verify_internal( sig_ref, v->msg, v->msg_sz, v->pk )==FD_MLDSA_SUCCESS );
    }
    FD_TEST( 0==memcmp( sig, sig_ref, sizeof(sig) ) );
    fd_shake256_oneshot( digest, 32UL, sig, sizeof(sig) );
    FD_TEST( 0==memcmp( digest, v->sig_h, 32UL ) );
  }

  /* NIST ACVP sigVer KATs (external valid/invalid + internal valid/invalid) */
  for( ulong i=0UL; i<sizeof(acvp_sv_vecs)/sizeof(acvp_sv_vecs[0]); i++ ) {
    fd_mldsa44_acvp_sv_t const * v = &acvp_sv_vecs[ i ];
    int exp = v->expect_ok ? FD_MLDSA_SUCCESS : FD_MLDSA_ERR_SIG;
    if( v->is_ext ) {
      FD_TEST( fd_mldsa44_verify( v->sig, v->msg, v->msg_sz, v->ctx, v->ctx_sz, v->pk )==exp );
      FD_TEST( ref_mldsa44_verify( v->sig, v->msg, v->msg_sz, v->ctx, v->ctx_sz, v->pk )==exp );
    } else {
      FD_TEST( fd_mldsa44_verify_internal( v->sig, v->msg, v->msg_sz, v->pk )==exp );
      FD_TEST( ref_mldsa44_verify_internal( v->sig, v->msg, v->msg_sz, v->pk )==exp );
    }
  }

  /* OpenSSL 3.5.9 sequential seed 00..1f, msg 40..5f, ctx "fd_1" */
  uchar seed[ 32 ], msg[ 32 ], zero_rnd[ 32 ] = {0};
  uchar ctx[ 4 ] = { 'f', 'd', '_', '1' };
  for( ulong i=0UL; i<32UL; i++ ) seed[ i ] = (uchar)i;
  for( ulong i=0UL; i<32UL; i++ ) msg[ i ]  = (uchar)(0x40UL + i);

  fd_mldsa44_keygen( pk, sk, seed );
  ref_mldsa44_keygen( pk_ref, sk_ref, seed );
  FD_TEST( 0==memcmp( pk, pk_ref, sizeof(pk) ) );
  FD_TEST( 0==memcmp( sk, sk_ref, sizeof(sk) ) );
  fd_shake256_oneshot( digest, 32UL, pk, sizeof(pk) );
  FD_TEST( 0==memcmp( digest, ossl_seq_pk_h, 32UL ) );
  fd_shake256_oneshot( digest, 32UL, sk, sizeof(sk) );
  FD_TEST( 0==memcmp( digest, ossl_seq_sk_h, 32UL ) );

  FD_TEST( fd_mldsa44_sign( sig, msg, sizeof(msg), ctx, sizeof(ctx), sk, zero_rnd )==FD_MLDSA_SUCCESS );
  FD_TEST( ref_mldsa44_sign( sig_ref, msg, sizeof(msg), ctx, sizeof(ctx), sk_ref, NULL )==FD_MLDSA_SUCCESS );
  FD_TEST( 0==memcmp( sig, sig_ref, sizeof(sig) ) );
  fd_shake256_oneshot( digest, 32UL, sig, sizeof(sig) );
  FD_TEST( 0==memcmp( digest, ossl_seq_sig_h, 32UL ) );

  FD_TEST( fd_mldsa44_verify( sig, msg, sizeof(msg), ctx, sizeof(ctx), pk )==FD_MLDSA_SUCCESS );
  FD_TEST( ref_mldsa44_verify( sig, msg, sizeof(msg), ctx, sizeof(ctx), pk )==FD_MLDSA_SUCCESS );

  /* OpenSSL 3.5.9 all-zero seed, empty message, empty context */
  fd_memset( seed, 0, sizeof(seed) );
  fd_mldsa44_keygen( pk, sk, seed );
  ref_mldsa44_keygen( pk_ref, sk_ref, seed );
  FD_TEST( 0==memcmp( pk, pk_ref, sizeof(pk) ) );
  FD_TEST( 0==memcmp( sk, sk_ref, sizeof(sk) ) );
  fd_shake256_oneshot( digest, 32UL, pk, sizeof(pk) );
  FD_TEST( 0==memcmp( digest, ossl_zero_pk_h, 32UL ) );
  fd_shake256_oneshot( digest, 32UL, sk, sizeof(sk) );
  FD_TEST( 0==memcmp( digest, ossl_zero_sk_h, 32UL ) );

  FD_TEST( fd_mldsa44_sign( sig, NULL, 0UL, NULL, 0UL, sk, NULL )==FD_MLDSA_SUCCESS );
  FD_TEST( ref_mldsa44_sign( sig_ref, NULL, 0UL, NULL, 0UL, sk_ref, zero_rnd )==FD_MLDSA_SUCCESS );
  FD_TEST( 0==memcmp( sig, sig_ref, sizeof(sig) ) );
  fd_shake256_oneshot( digest, 32UL, sig, sizeof(sig) );
  FD_TEST( 0==memcmp( digest, ossl_zero_sig_h, 32UL ) );

  FD_TEST( fd_mldsa44_verify( sig, NULL, 0UL, NULL, 0UL, pk )==FD_MLDSA_SUCCESS );
  FD_TEST( ref_mldsa44_verify( sig, NULL, 0UL, NULL, 0UL, pk )==FD_MLDSA_SUCCESS );
}

static void
test_mldsa44_edge_and_negative( fd_rng_t * rng ) {
  /* Unaligned (+1 byte) buffers */
  uchar seed_buf[ FD_MLDSA44_SEED_SZ    + 1 ];
  uchar rnd_buf [ FD_MLDSA44_RND_SZ     + 1 ];
  uchar pk_buf  [ FD_MLDSA44_PK_SZ      + 1 ];
  uchar sk_buf  [ FD_MLDSA44_SK_SZ      + 1 ];
  uchar sig_buf [ FD_MLDSA44_SIG_SZ     + 1 ];
  uchar msg_buf [ 512                   + 1 ];
  uchar ctx_buf [ FD_MLDSA44_CTX_MAX_SZ + 2 ];

  uchar * seed = seed_buf + 1;
  uchar * rnd  = rnd_buf  + 1;
  uchar * pk   = pk_buf   + 1;
  uchar * sk   = sk_buf   + 1;
  uchar * sig  = sig_buf  + 1;
  uchar * msg  = msg_buf  + 1;
  uchar * ctx  = ctx_buf  + 1;

  uchar pk_ref[ FD_MLDSA44_PK_SZ ], sk_ref[ FD_MLDSA44_SK_SZ ];
  uchar sig_ref[ FD_MLDSA44_SIG_SZ ], sig_det[ FD_MLDSA44_SIG_SZ ];

  /* Randomized cross-check: active vs ref across sizes, contexts, hedged & internal */
  for( ulong iter=0UL; iter<32UL; iter++ ) {
    for( ulong i=0UL; i<FD_MLDSA44_SEED_SZ; i++ ) seed[ i ] = fd_rng_uchar( rng );
    for( ulong i=0UL; i<FD_MLDSA44_RND_SZ;  i++ ) rnd [ i ] = fd_rng_uchar( rng );
    ulong msg_sz = (iter==0UL) ? 0UL : (iter==1UL ? 512UL : fd_rng_ulong_roll( rng, 513UL ));
    ulong ctx_sz = (iter==0UL) ? 0UL : (iter==1UL ? 255UL : fd_rng_ulong_roll( rng, 256UL ));
    for( ulong i=0UL; i<msg_sz; i++ ) msg[ i ] = fd_rng_uchar( rng );
    for( ulong i=0UL; i<ctx_sz; i++ ) ctx[ i ] = fd_rng_uchar( rng );

    fd_mldsa44_keygen( pk, sk, seed );
    ref_mldsa44_keygen( pk_ref, sk_ref, seed );
    FD_TEST( 0==memcmp( pk, pk_ref, FD_MLDSA44_PK_SZ ) );
    FD_TEST( 0==memcmp( sk, sk_ref, FD_MLDSA44_SK_SZ ) );

    /* External hedged sign */
    FD_TEST( fd_mldsa44_sign( sig, msg, msg_sz, ctx, ctx_sz, sk, rnd )==FD_MLDSA_SUCCESS );
    FD_TEST( ref_mldsa44_sign( sig_ref, msg, msg_sz, ctx, ctx_sz, sk_ref, rnd )==FD_MLDSA_SUCCESS );
    FD_TEST( 0==memcmp( sig, sig_ref, FD_MLDSA44_SIG_SZ ) );
    FD_TEST( fd_mldsa44_verify( sig, msg, msg_sz, ctx, ctx_sz, pk )==FD_MLDSA_SUCCESS );
    FD_TEST( ref_mldsa44_verify( sig, msg, msg_sz, ctx, ctx_sz, pk )==FD_MLDSA_SUCCESS );

    /* External deterministic sign (NULL rnd) differs from hedged */
    FD_TEST( fd_mldsa44_sign( sig_det, msg, msg_sz, ctx, ctx_sz, sk, NULL )==FD_MLDSA_SUCCESS );
    FD_TEST( ref_mldsa44_sign( sig_ref, msg, msg_sz, ctx, ctx_sz, sk_ref, NULL )==FD_MLDSA_SUCCESS );
    FD_TEST( 0==memcmp( sig_det, sig_ref, FD_MLDSA44_SIG_SZ ) );
    FD_TEST( 0!=memcmp( sig_det, sig, FD_MLDSA44_SIG_SZ ) );
    FD_TEST( fd_mldsa44_verify( sig_det, msg, msg_sz, ctx, ctx_sz, pk )==FD_MLDSA_SUCCESS );

    /* Internal sign & verify */
    fd_mldsa44_sign_internal( sig, msg, msg_sz, sk, rnd );
    ref_mldsa44_sign_internal( sig_ref, msg, msg_sz, sk_ref, rnd );
    FD_TEST( 0==memcmp( sig, sig_ref, FD_MLDSA44_SIG_SZ ) );
    FD_TEST( fd_mldsa44_verify_internal( sig, msg, msg_sz, pk )==FD_MLDSA_SUCCESS );
    FD_TEST( ref_mldsa44_verify_internal( sig, msg, msg_sz, pk )==FD_MLDSA_SUCCESS );
  }

  /* Context length > 255 must fail with FD_MLDSA_ERR_INVAL */
  FD_TEST( fd_mldsa44_sign( sig, msg, 16UL, ctx, 256UL, sk, NULL )==FD_MLDSA_ERR_INVAL );
  FD_TEST( ref_mldsa44_sign( sig, msg, 16UL, ctx, 256UL, sk, NULL )==FD_MLDSA_ERR_INVAL );
  FD_TEST( fd_mldsa44_verify( sig, msg, 16UL, ctx, 256UL, pk )==FD_MLDSA_ERR_INVAL );
  FD_TEST( ref_mldsa44_verify( sig, msg, 16UL, ctx, 256UL, pk )==FD_MLDSA_ERR_INVAL );

  /* Negative verification tests on a fresh valid signature */
  for( ulong i=0UL; i<32UL; i++ ) seed[ i ] = (uchar)(0xA0UL + i);
  for( ulong i=0UL; i<64UL; i++ ) msg[ i ]  = (uchar)(0x10UL + i);
  for( ulong i=0UL; i<8UL;  i++ ) ctx[ i ]  = (uchar)(0x20UL + i);
  fd_mldsa44_keygen( pk, sk, seed );
  FD_TEST( fd_mldsa44_sign( sig, msg, 64UL, ctx, 8UL, sk, NULL )==FD_MLDSA_SUCCESS );
  FD_TEST( fd_mldsa44_verify( sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_SUCCESS );
  FD_TEST( ref_mldsa44_verify( sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_SUCCESS );

  uchar bad_sig[ FD_MLDSA44_SIG_SZ ];
  uchar bad_pk [ FD_MLDSA44_PK_SZ  ];
  uchar bad_msg[ 64 ];
  uchar bad_ctx[ 8 ];

  /* 1. Tampered c_tilde */
  fd_memcpy( bad_sig, sig, sizeof(bad_sig) );
  bad_sig[ 0 ] ^= 0x01;
  FD_TEST( fd_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );
  FD_TEST( ref_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );

  /* 2. Tampered z (valid norm, wrong value) */
  fd_memcpy( bad_sig, sig, sizeof(bad_sig) );
  bad_sig[ 32 ] ^= 0x01;
  FD_TEST( fd_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );
  FD_TEST( ref_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );

  /* 3. Tampered z violating ||z||_inf < gamma1 - beta (inject coeff = gamma1 - beta = 130994 -> encoded 78) */
  fd_memcpy( bad_sig, sig, sizeof(bad_sig) );
  fd_mldsa_poly_t z0;
  fd_mldsa_polyz_unpack( &z0, bad_sig + 32UL );
  z0.coeff[ 0 ] = FD_MLDSA44_GAMMA1 - FD_MLDSA44_BETA;
  fd_mldsa_polyz_pack( bad_sig + 32UL, &z0 );
  FD_TEST( fd_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );
  FD_TEST( ref_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );

  z0.coeff[ 0 ] = -(FD_MLDSA44_GAMMA1 - FD_MLDSA44_BETA);
  fd_mldsa_polyz_pack( bad_sig + 32UL, &z0 );
  FD_TEST( fd_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );
  FD_TEST( ref_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );

  /* 4. HintBitUnpack strict validation corner cases */
  ulong const hint_off = 32UL + FD_MLDSA44_L * FD_MLDSA44_POLYZ_PACKED_SZ;

  /* 4a. end > omega (81 > 80) */
  fd_memcpy( bad_sig, sig, sizeof(bad_sig) );
  bad_sig[ hint_off + FD_MLDSA44_OMEGA + 3UL ] = (uchar)(FD_MLDSA44_OMEGA + 1UL);
  FD_TEST( fd_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );
  FD_TEST( ref_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );

  /* 4b. Non-monotonic offsets (end[0] = 5, end[1] = 4) */
  fd_memcpy( bad_sig, sig, sizeof(bad_sig) );
  fd_memset( bad_sig + hint_off, 0, FD_MLDSA44_HINT_PACKED_SZ );
  bad_sig[ hint_off + 0UL ] = 1; bad_sig[ hint_off + 1UL ] = 2;
  bad_sig[ hint_off + 2UL ] = 3; bad_sig[ hint_off + 3UL ] = 4;
  bad_sig[ hint_off + 4UL ] = 5;
  bad_sig[ hint_off + FD_MLDSA44_OMEGA + 0UL ] = 5;
  bad_sig[ hint_off + FD_MLDSA44_OMEGA + 1UL ] = 4;
  bad_sig[ hint_off + FD_MLDSA44_OMEGA + 2UL ] = 5;
  bad_sig[ hint_off + FD_MLDSA44_OMEGA + 3UL ] = 5;
  FD_TEST( fd_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );
  FD_TEST( ref_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );

  /* 4c. Duplicate / unsorted hint index within a polynomial */
  fd_memcpy( bad_sig, sig, sizeof(bad_sig) );
  fd_memset( bad_sig + hint_off, 0, FD_MLDSA44_HINT_PACKED_SZ );
  bad_sig[ hint_off + 0UL ] = 10;
  bad_sig[ hint_off + 1UL ] = 10;
  bad_sig[ hint_off + FD_MLDSA44_OMEGA + 0UL ] = 2;
  bad_sig[ hint_off + FD_MLDSA44_OMEGA + 1UL ] = 2;
  bad_sig[ hint_off + FD_MLDSA44_OMEGA + 2UL ] = 2;
  bad_sig[ hint_off + FD_MLDSA44_OMEGA + 3UL ] = 2;
  FD_TEST( fd_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );
  FD_TEST( ref_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );

  bad_sig[ hint_off + 1UL ] = 9;
  FD_TEST( fd_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );
  FD_TEST( ref_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );

  /* 4d. Non-zero trailing padding byte in hint section */
  fd_memcpy( bad_sig, sig, sizeof(bad_sig) );
  if( bad_sig[ hint_off + FD_MLDSA44_OMEGA + 3UL ] < FD_MLDSA44_OMEGA ) {
    bad_sig[ hint_off + FD_MLDSA44_OMEGA - 1UL ] = 1;
    FD_TEST( fd_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );
    FD_TEST( ref_mldsa44_verify( bad_sig, msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );
  }

  /* 5. Tampered pk, msg, ctx, wrong ctx_sz */
  fd_memcpy( bad_pk, pk, sizeof(bad_pk) );
  bad_pk[ 32 ] ^= 0x01;
  FD_TEST( fd_mldsa44_verify( sig, msg, 64UL, ctx, 8UL, bad_pk )==FD_MLDSA_ERR_SIG );
  FD_TEST( ref_mldsa44_verify( sig, msg, 64UL, ctx, 8UL, bad_pk )==FD_MLDSA_ERR_SIG );

  fd_memcpy( bad_msg, msg, 64UL );
  bad_msg[ 0 ] ^= 0x80;
  FD_TEST( fd_mldsa44_verify( sig, bad_msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );
  FD_TEST( ref_mldsa44_verify( sig, bad_msg, 64UL, ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );

  fd_memcpy( bad_ctx, ctx, 8UL );
  bad_ctx[ 0 ] ^= 0x01;
  FD_TEST( fd_mldsa44_verify( sig, msg, 64UL, bad_ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );
  FD_TEST( ref_mldsa44_verify( sig, msg, 64UL, bad_ctx, 8UL, pk )==FD_MLDSA_ERR_SIG );

  FD_TEST( fd_mldsa44_verify( sig, msg, 64UL, ctx, 7UL, pk )==FD_MLDSA_ERR_SIG );
  FD_TEST( ref_mldsa44_verify( sig, msg, 64UL, ctx, 7UL, pk )==FD_MLDSA_ERR_SIG );
  FD_TEST( fd_mldsa44_verify_internal( sig, msg, 64UL, pk )==FD_MLDSA_ERR_SIG );
  FD_TEST( ref_mldsa44_verify_internal( sig, msg, 64UL, pk )==FD_MLDSA_ERR_SIG );
}

static void
bench_mldsa44( fd_rng_t * rng ) {
  uchar seed[ FD_MLDSA44_SEED_SZ ], msg[ 64 ], ctx[ 4 ] = { 1, 2, 3, 4 };
  uchar pk[ FD_MLDSA44_PK_SZ ], sk[ FD_MLDSA44_SK_SZ ], sig[ FD_MLDSA44_SIG_SZ ];
  for( ulong i=0UL; i<sizeof(seed); i++ ) seed[ i ] = fd_rng_uchar( rng );
  for( ulong i=0UL; i<sizeof(msg);  i++ ) msg [ i ] = fd_rng_uchar( rng );

  fd_mldsa44_keygen( pk, sk, seed );
  FD_TEST( fd_mldsa44_sign( sig, msg, sizeof(msg), ctx, sizeof(ctx), sk, NULL )==FD_MLDSA_SUCCESS );
  FD_TEST( fd_mldsa44_verify( sig, msg, sizeof(msg), ctx, sizeof(ctx), pk )==FD_MLDSA_SUCCESS );

  ulong const iters = 500UL;
  long dt_kg = -fd_log_wallclock();
  for( ulong i=0UL; i<iters; i++ ) fd_mldsa44_keygen( pk, sk, seed );
  dt_kg += fd_log_wallclock();

  long dt_sg = -fd_log_wallclock();
  for( ulong i=0UL; i<iters; i++ ) FD_TEST( fd_mldsa44_sign( sig, msg, sizeof(msg), ctx, sizeof(ctx), sk, NULL )==FD_MLDSA_SUCCESS );
  dt_sg += fd_log_wallclock();

  long dt_vf = -fd_log_wallclock();
  for( ulong i=0UL; i<iters; i++ ) FD_TEST( fd_mldsa44_verify( sig, msg, sizeof(msg), ctx, sizeof(ctx), pk )==FD_MLDSA_SUCCESS );
  dt_vf += fd_log_wallclock();

  ulong const ref_iters = 50UL;
  long r_kg = -fd_log_wallclock();
  for( ulong i=0UL; i<ref_iters; i++ ) ref_mldsa44_keygen( pk, sk, seed );
  r_kg += fd_log_wallclock();

  long r_sg = -fd_log_wallclock();
  for( ulong i=0UL; i<ref_iters; i++ ) FD_TEST( ref_mldsa44_sign( sig, msg, sizeof(msg), ctx, sizeof(ctx), sk, NULL )==FD_MLDSA_SUCCESS );
  r_sg += fd_log_wallclock();

  long r_vf = -fd_log_wallclock();
  for( ulong i=0UL; i<ref_iters; i++ ) FD_TEST( ref_mldsa44_verify( sig, msg, sizeof(msg), ctx, sizeof(ctx), pk )==FD_MLDSA_SUCCESS );
  r_vf += fd_log_wallclock();

  FD_LOG_NOTICE(( "mldsa44 active: keygen %.2f us, sign %.2f us, verify %.2f us",
                  (double)dt_kg / (double)(1000UL*iters),
                  (double)dt_sg / (double)(1000UL*iters),
                  (double)dt_vf / (double)(1000UL*iters) ));
  FD_LOG_NOTICE(( "mldsa44 ref   : keygen %.2f us, sign %.2f us, verify %.2f us",
                  (double)r_kg  / (double)(1000UL*ref_iters),
                  (double)r_sg  / (double)(1000UL*ref_iters),
                  (double)r_vf  / (double)(1000UL*ref_iters) ));
}

int
main( int     argc,
      char ** argv ) {
  fd_boot( &argc, &argv );

  fd_rng_t _rng[1]; fd_rng_t * rng = fd_rng_join( fd_rng_new( _rng, 0U, 0UL ) );

  test_mldsa44_kats();
  FD_LOG_NOTICE(( "FIPS 204 ML-DSA-44 known-answer tests (NIST ACVP + OpenSSL): pass" ));

  test_mldsa44_edge_and_negative( rng );
  FD_LOG_NOTICE(( "Validation, unaligned, context, and negative tests: pass" ));

  bench_mldsa44( rng );

  fd_rng_delete( fd_rng_leave( rng ) );
  FD_LOG_NOTICE(( "pass" ));
  fd_halt();
  return 0;
}

#include "../fd_ballet.h"
#include "fd_mlkem.h"

/* Instantiate the portable reference implementation under ref_mlkem768_*
   so unit tests always verify both the active backend (s2n-bignum AVX2
   on x86-64) and the portable reference implementation side-by-side. */

#define FD_MLKEM_FORCE_REF
#define FD_MLKEM_API(name) ref_mlkem768_##name
#include "ref/fd_mlkem.c"
#undef FD_MLKEM_API
#undef FD_MLKEM_FORCE_REF

struct fd_mlkem768_kat {
  uchar seed[ FD_MLKEM768_SEED_SZ ];
  uchar rand[ FD_MLKEM768_RAND_SZ ];
  uchar ek_sha3_256[ 32 ];
  uchar ct_sha3_256[ 32 ];
  uchar ss[ FD_MLKEM768_SHARED_SECRET_SZ ];
};
typedef struct fd_mlkem768_kat fd_mlkem768_kat_t;

#define SEQ64 \
  0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x09,0x0a,0x0b,0x0c,0x0d,0x0e,0x0f, \
  0x10,0x11,0x12,0x13,0x14,0x15,0x16,0x17,0x18,0x19,0x1a,0x1b,0x1c,0x1d,0x1e,0x1f, \
  0x20,0x21,0x22,0x23,0x24,0x25,0x26,0x27,0x28,0x29,0x2a,0x2b,0x2c,0x2d,0x2e,0x2f, \
  0x30,0x31,0x32,0x33,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,0x3b,0x3c,0x3d,0x3e,0x3f

#define SEQ32_40 \
  0x40,0x41,0x42,0x43,0x44,0x45,0x46,0x47,0x48,0x49,0x4a,0x4b,0x4c,0x4d,0x4e,0x4f, \
  0x50,0x51,0x52,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x5b,0x5c,0x5d,0x5e,0x5f

static fd_mlkem768_kat_t const kat_vectors[] = {
  /* Sequential seed 00..3f, rand 40..5f (verified against OpenSSL 3.5) */
  {
    { SEQ64 },
    { SEQ32_40 },
    { 0xa2,0x4e,0x16,0xd8,0xf8,0xf9,0x38,0x3a,0x95,0xb7,0x70,0x50,0xf4,0xd9,0xfd,0x2f,
      0x57,0x33,0xee,0xc1,0xd6,0x3e,0xf3,0xc2,0x3e,0xbf,0x99,0x18,0x17,0x36,0x69,0xa7 },
    { 0xb4,0xcf,0xbd,0x24,0xce,0xf6,0x7a,0xfd,0x37,0x64,0x27,0x6c,0x69,0x80,0xe0,0xf8,
      0x8f,0x8e,0x9c,0xa5,0x7f,0x59,0xb7,0xf1,0x2f,0xe1,0xa9,0xc1,0xe7,0x2f,0x47,0x10 },
    { 0x9c,0xdd,0xd0,0x89,0xff,0xe7,0x0e,0x39,0x96,0xe7,0x6f,0x7c,0x8d,0x06,0x74,0x6d,
      0xf3,0x4d,0x07,0xe8,0x65,0x7b,0xc0,0xfc,0xf2,0xbb,0x0e,0x1c,0x30,0x84,0xae,0xa1 }
  },
  /* All-zero seed and rand */
  {
    { 0 },
    { 0 },
    { 0x07,0xf8,0x1a,0x8b,0x0e,0x26,0x6a,0x3e,0xe9,0x2d,0x3a,0x63,0xcd,0xae,0x5c,0xff,
      0x92,0x19,0x05,0x54,0x4c,0x9d,0xd7,0x97,0xa8,0x49,0xe1,0xd0,0x54,0x18,0x0e,0xca },
    { 0x45,0x8a,0x98,0x96,0xb2,0x6a,0x4c,0xba,0x61,0x3b,0x45,0x28,0x8e,0x09,0xd8,0x9f,
      0x68,0x8d,0x69,0xf1,0x81,0xd4,0xf1,0x1e,0x3c,0x48,0x60,0x57,0xfb,0x30,0x66,0xac },
    { 0xb4,0xd2,0x9c,0xd5,0x5b,0xab,0x43,0xe1,0x65,0x54,0xb7,0x4b,0x90,0x98,0xcd,0xfc,
      0xe5,0x83,0x99,0x6c,0x96,0x8b,0xcd,0x2c,0xfd,0x1a,0xd9,0x45,0x5e,0x35,0x1f,0xbf }
  },
};

static void
test_mlkem768_kat( fd_mlkem768_kat_t const * kat ) {
  uchar ek[ FD_MLKEM768_EK_SZ ], ek_ref[ FD_MLKEM768_EK_SZ ];
  uchar ct[ FD_MLKEM768_CT_SZ ], ct_ref[ FD_MLKEM768_CT_SZ ];
  uchar ss_enc[ 32 ], ss_dec[ 32 ];
  uchar ss_enc_ref[ 32 ], ss_dec_ref[ 32 ];
  uchar digest[ 32 ];

  fd_mlkem768_keygen( ek, kat->seed );
  ref_mlkem768_keygen( ek_ref, kat->seed );
  FD_TEST( 0==memcmp( ek, ek_ref, sizeof(ek) ) );

  fd_mlkem_sha3_256( digest, ek, sizeof(ek) );
  FD_TEST( 0==memcmp( digest, kat->ek_sha3_256, 32UL ) );

  FD_TEST( fd_mlkem768_encaps( ct, ss_enc, ek, kat->rand )==FD_MLKEM_SUCCESS );
  FD_TEST( ref_mlkem768_encaps( ct_ref, ss_enc_ref, ek_ref, kat->rand )==FD_MLKEM_SUCCESS );
  FD_TEST( 0==memcmp( ct, ct_ref, sizeof(ct) ) );
  FD_TEST( 0==memcmp( ss_enc, ss_enc_ref, 32UL ) );
  FD_TEST( 0==memcmp( ss_enc, kat->ss, 32UL ) );

  fd_mlkem_sha3_256( digest, ct, sizeof(ct) );
  FD_TEST( 0==memcmp( digest, kat->ct_sha3_256, 32UL ) );

  fd_mlkem768_decaps( ss_dec, ct, kat->seed );
  ref_mlkem768_decaps( ss_dec_ref, ct, kat->seed );
  FD_TEST( 0==memcmp( ss_dec, kat->ss, 32UL ) );
  FD_TEST( 0==memcmp( ss_dec, ss_dec_ref, 32UL ) );
}

static void
test_mlkem768_edge_cases( fd_rng_t * rng ) {
  /* Unaligned buffers (+1 byte offset) */
  uchar seed_buf[ FD_MLKEM768_SEED_SZ + 1 ];
  uchar rand_buf[ FD_MLKEM768_RAND_SZ + 1 ];
  uchar ek_buf  [ FD_MLKEM768_EK_SZ   + 1 ];
  uchar ct_buf  [ FD_MLKEM768_CT_SZ   + 1 ];
  uchar ss1_buf [ FD_MLKEM768_SHARED_SECRET_SZ + 1 ];
  uchar ss2_buf [ FD_MLKEM768_SHARED_SECRET_SZ + 1 ];
  uchar * seed = seed_buf + 1;
  uchar * rand = rand_buf + 1;
  uchar * ek   = ek_buf   + 1;
  uchar * ct   = ct_buf   + 1;
  uchar * ss1  = ss1_buf  + 1;
  uchar * ss2  = ss2_buf  + 1;

  for( ulong iter=0UL; iter<64UL; iter++ ) {
    for( ulong i=0UL; i<FD_MLKEM768_SEED_SZ; i++ ) seed[ i ] = fd_rng_uchar( rng );
    for( ulong i=0UL; i<FD_MLKEM768_RAND_SZ; i++ ) rand[ i ] = fd_rng_uchar( rng );

    fd_mlkem768_keygen( ek, seed );
    FD_TEST( fd_mlkem768_encaps( ct, ss1, ek, rand )==FD_MLKEM_SUCCESS );
    fd_mlkem768_decaps( ss2, ct, seed );
    FD_TEST( 0==memcmp( ss1, ss2, 32UL ) );

    /* Cross-check against reference backend */
    uchar ek_ref[ FD_MLKEM768_EK_SZ ], ct_ref[ FD_MLKEM768_CT_SZ ];
    uchar ss_ref_enc[ 32 ], ss_ref_dec[ 32 ];
    ref_mlkem768_keygen( ek_ref, seed );
    FD_TEST( 0==memcmp( ek, ek_ref, FD_MLKEM768_EK_SZ ) );
    FD_TEST( ref_mlkem768_encaps( ct_ref, ss_ref_enc, ek_ref, rand )==FD_MLKEM_SUCCESS );
    FD_TEST( 0==memcmp( ct, ct_ref, FD_MLKEM768_CT_SZ ) );
    FD_TEST( 0==memcmp( ss1, ss_ref_enc, 32UL ) );
    ref_mlkem768_decaps( ss_ref_dec, ct, seed );
    FD_TEST( 0==memcmp( ss2, ss_ref_dec, 32UL ) );

    /* Implicit rejection on corrupted ciphertext: must equal J(z || ct_bad) */
    uchar ct_bad[ FD_MLKEM768_CT_SZ ];
    fd_memcpy( ct_bad, ct, sizeof(ct_bad) );
    ct_bad[ fd_rng_ulong_roll( rng, sizeof(ct_bad) ) ] ^= (uchar)(1U << (fd_rng_uint( rng ) & 7U));

    uchar ss_rej[ 32 ], ss_rej_ref[ 32 ], ss_rej_exp[ 32 ];
    fd_mlkem768_decaps( ss_rej, ct_bad, seed );
    ref_mlkem768_decaps( ss_rej_ref, ct_bad, seed );
    fd_mlkem_j( ss_rej_exp, seed + 32UL, ct_bad, sizeof(ct_bad) );
    FD_TEST( 0==memcmp( ss_rej, ss_rej_exp, 32UL ) );
    FD_TEST( 0==memcmp( ss_rej, ss_rej_ref, 32UL ) );
    FD_TEST( 0!=memcmp( ss_rej, ss1, 32UL ) );
  }

  /* Encapsulation key modulus check (FIPS 203 Section 7.2):
     inject coefficient 3329 (0x0d01) at both even and odd 12-bit slots
     across every polynomial in ek. */
  for( ulong poly=0UL; poly<FD_MLKEM768_K; poly++ ) {
    uchar ek_bad[ FD_MLKEM768_EK_SZ ];
    uchar ss_bad[ 32 ];
    ulong base = 384UL * poly;

    /* Even slot (c0 = 3329 = 0x0d01) */
    fd_memcpy( ek_bad, ek, sizeof(ek_bad) );
    ek_bad[ base + 0UL ] = 0x01;
    ek_bad[ base + 1UL ] = (uchar)((ek_bad[ base + 1UL ] & 0xF0) | 0x0D);
    fd_memset( ss_bad, 0xAA, 32UL );
    FD_TEST( fd_mlkem768_encaps( ct, ss_bad, ek_bad, rand )==FD_MLKEM_ERR_INVAL );
    FD_TEST( ref_mlkem768_encaps( ct, ss_bad, ek_bad, rand )==FD_MLKEM_ERR_INVAL );
    uchar zeros[ 32 ] = {0};
    FD_TEST( 0==memcmp( ss_bad, zeros, 32UL ) );

    /* Odd slot (c1 = 3329 = 0x0d01) */
    fd_memcpy( ek_bad, ek, sizeof(ek_bad) );
    ek_bad[ base + 382UL ] = (uchar)((ek_bad[ base + 382UL ] & 0x0F) | 0x10);
    ek_bad[ base + 383UL ] = 0xD0;
    fd_memset( ss_bad, 0xAA, 32UL );
    FD_TEST( fd_mlkem768_encaps( ct, ss_bad, ek_bad, rand )==FD_MLKEM_ERR_INVAL );
    FD_TEST( ref_mlkem768_encaps( ct, ss_bad, ek_bad, rand )==FD_MLKEM_ERR_INVAL );
    FD_TEST( 0==memcmp( ss_bad, zeros, 32UL ) );
  }
}

static void
bench_mlkem768( fd_rng_t * rng ) {
  uchar seed[ FD_MLKEM768_SEED_SZ ], rand[ FD_MLKEM768_RAND_SZ ];
  uchar ek[ FD_MLKEM768_EK_SZ ], ct[ FD_MLKEM768_CT_SZ ], ss[ 32 ];
  for( ulong i=0UL; i<sizeof(seed); i++ ) seed[ i ] = fd_rng_uchar( rng );
  for( ulong i=0UL; i<sizeof(rand); i++ ) rand[ i ] = fd_rng_uchar( rng );
  fd_mlkem768_keygen( ek, seed );
  FD_TEST( fd_mlkem768_encaps( ct, ss, ek, rand )==FD_MLKEM_SUCCESS );

  ulong const iters = 1000UL;
  long dt_kg = -fd_log_wallclock();
  for( ulong i=0UL; i<iters; i++ ) fd_mlkem768_keygen( ek, seed );
  dt_kg += fd_log_wallclock();

  long dt_enc = -fd_log_wallclock();
  for( ulong i=0UL; i<iters; i++ ) FD_TEST( fd_mlkem768_encaps( ct, ss, ek, rand )==FD_MLKEM_SUCCESS );
  dt_enc += fd_log_wallclock();

  long dt_dec = -fd_log_wallclock();
  for( ulong i=0UL; i<iters; i++ ) fd_mlkem768_decaps( ss, ct, seed );
  dt_dec += fd_log_wallclock();

  FD_LOG_NOTICE(( "mlkem768: keygen %.2f us, encaps %.2f us, decaps %.2f us",
                  (double)dt_kg  / (double)(1000UL*iters),
                  (double)dt_enc / (double)(1000UL*iters),
                  (double)dt_dec / (double)(1000UL*iters) ));
}

int
main( int     argc,
      char ** argv ) {
  fd_boot( &argc, &argv );

  fd_rng_t _rng[1]; fd_rng_t * rng = fd_rng_join( fd_rng_new( _rng, 0U, 0UL ) );

  for( ulong i=0UL; i<sizeof(kat_vectors)/sizeof(kat_vectors[0]); i++ ) {
    test_mlkem768_kat( &kat_vectors[ i ] );
  }
  FD_LOG_NOTICE(( "FIPS 203 ML-KEM-768 known-answer tests: pass" ));

  test_mlkem768_edge_cases( rng );
  FD_LOG_NOTICE(( "Validation, unaligned, and implicit rejection tests: pass" ));

  bench_mlkem768( rng );

  fd_rng_delete( fd_rng_leave( rng ) );
  FD_LOG_NOTICE(( "pass" ));
  fd_halt();
  return 0;
}

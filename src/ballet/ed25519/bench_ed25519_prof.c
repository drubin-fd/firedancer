/* bench_ed25519_prof.c — focused profiling harness for the AVX-512
   ed25519 implementation.  Isolates the hot primitives so AMDuProf can
   attribute samples cleanly.  Usage:
     bench_ed25519_prof <what> <iters>
   where <what> in { mul, sqr, dbl, add, verify, dsm, inv, all }. */

#include "fd_ed25519.h"
#include "fd_curve25519.h"
#include "avx512/fd_r52x5_inl.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static fd_rng_t _rng[1];

static void
rand_bytes( fd_rng_t * rng, uchar * p, ulong n ) {
  for( ulong i=0; i<n; i++ ) p[i] = fd_rng_uchar( rng );
}

int
main( int argc, char ** argv ) {
  fd_boot( &argc, &argv );
  fd_rng_t * rng = fd_rng_join( fd_rng_new( _rng, 1234U, 0UL ) );
  fd_sha512_t _sha[1]; fd_sha512_t * sha = fd_sha512_join( fd_sha512_new( _sha ) );

  char const * what  = argc>1 ? argv[1] : "all";
  ulong        iters = argc>2 ? strtoul( argv[2], NULL, 0 ) : 1000000UL;

  /* Prepare a valid signature/pubkey/msg for verify. */
  uchar msg[1024]; rand_bytes( rng, msg, sizeof(msg) );
  uchar prv[32];   rand_bytes( rng, prv, 32 );
  uchar pub[32];   fd_ed25519_public_from_private( pub, prv, sha );
  uchar sig[64];   fd_ed25519_sign( sig, msg, 512UL, pub, prv, sha );

  /* Field element inputs. */
  fd_f25519_t fa[1], fb[1], fr[1];
  fd_f25519_rng_unsafe( fa, rng );
  fd_f25519_rng_unsafe( fb, rng );

  /* Point inputs (affine, decompressed). */
  fd_ed25519_point_t A[1], B[1], R[1];
  fd_ed25519_point_frombytes( A, pub );
  fd_ed25519_point_frombytes( B, pub );

  uchar n1[32]; rand_bytes( rng, n1, 32 ); n1[31] &= 0x0f;
  uchar n2[32]; rand_bytes( rng, n2, 32 ); n2[31] &= 0x0f;

  /* Volatile pointers defeat the optimizer without needing scalar
     FD_COMPILER_FORGET on aggregate types. */
  fd_f25519_t        * volatile pfa = fa;
  fd_f25519_t        * volatile pfb = fb;
  fd_ed25519_point_t * volatile pA  = A;
  fd_ed25519_point_t * volatile pB  = B;
  ulong sink = 0;

  if( !strcmp(what,"mul") || !strcmp(what,"all") ) {
    /* Dependency chain: fr = fr*fb, prevents hoisting; measures latency. */
    fd_f25519_set( fr, pfa );
    long d = fd_log_wallclock();
    for( ulong i=0; i<iters; i++ ) fd_f25519_mul( fr, fr, pfb );
    d = fd_log_wallclock()-d; sink += (ulong)fr->el[0];
    printf( "mul(lat)  %10.4f ns/call  (%lu iters)\n", (double)d/(double)iters, iters );
  }
  if( !strcmp(what,"sqr") || !strcmp(what,"all") ) {
    fd_f25519_set( fr, pfa );
    long d = fd_log_wallclock();
    for( ulong i=0; i<iters; i++ ) fd_f25519_sqr( fr, fr );
    d = fd_log_wallclock()-d; sink += (ulong)fr->el[0];
    printf( "sqr(lat)  %10.4f ns/call  (%lu iters)\n", (double)d/(double)iters, iters );
  }
  if( !strcmp(what,"mult") || !strcmp(what,"all") ) {
    /* Throughput: independent muls via FD_COMPILER_FORGET on inputs. */
    long d = fd_log_wallclock();
    for( ulong i=0; i<iters; i++ ) { fd_f25519_mul( fr, pfa, pfb ); FD_COMPILER_FORGET( pfa ); FD_COMPILER_FORGET( pfb ); }
    d = fd_log_wallclock()-d; sink += (ulong)fr->el[0];
    printf( "mul(tput) %10.4f ns/call  (%lu iters)\n", (double)d/(double)iters, iters );
  }
  if( !strcmp(what,"inv") || !strcmp(what,"all") ) {
    ulong it = iters/50 ? iters/50 : 1;
    long d = fd_log_wallclock();
    for( ulong i=0; i<it; i++ ) fd_f25519_inv( fr, pfa );
    d = fd_log_wallclock()-d; sink += (ulong)fr->el[0];
    printf( "inv     %10.4f ns/call  (%lu iters)\n", (double)d/(double)it, it );
  }
  if( !strcmp(what,"dbl") || !strcmp(what,"all") ) {
    long d = fd_log_wallclock();
    for( ulong i=0; i<iters; i++ ) fd_ed25519_point_dbl( R, pA );
    d = fd_log_wallclock()-d; sink += (ulong)R->P0[0];
    printf( "dbl     %10.4f ns/call  (%lu iters)\n", (double)d/(double)iters, iters );
  }
  if( !strcmp(what,"add") || !strcmp(what,"all") ) {
    long d = fd_log_wallclock();
    for( ulong i=0; i<iters; i++ ) fd_ed25519_point_add( R, pA, pB );
    d = fd_log_wallclock()-d; sink += (ulong)R->P0[0];
    printf( "add     %10.4f ns/call  (%lu iters)\n", (double)d/(double)iters, iters );
  }
  if( !strcmp(what,"dbl2il") || !strcmp(what,"all") ) {
    /* Two independent doubling chains interleaved — probes dbl headroom. */
    fd_ed25519_point_t D0[1], D1[1];
    fd_ed25519_point_set( D0, A ); fd_ed25519_point_set( D1, B );
    long d = fd_log_wallclock();
    for( ulong i=0; i<iters; i++ ) { fd_ed25519_point_dbl( D0, D0 ); fd_ed25519_point_dbl( D1, D1 ); }
    d = fd_log_wallclock()-d; sink += (ulong)D0->P0[0] + (ulong)D1->P0[0];
    printf( "dbl2il  %10.4f ns/pair (%lu iters)\n", (double)d/(double)iters, iters );
  }
  if( !strcmp(what,"dsm") || !strcmp(what,"all") ) {
    ulong it = iters/20 ? iters/20 : 1;
    long d = fd_log_wallclock();
    for( ulong i=0; i<it; i++ ) fd_ed25519_double_scalar_mul_base( R, n1, pA, n2 );
    d = fd_log_wallclock()-d; sink += (ulong)R->P0[0];
    printf( "dsm     %10.4f ns/call  (%lu iters)\n", (double)d/(double)it, it );
  }
  if( !strcmp(what,"decode2") || !strcmp(what,"all") ) {
    fd_ed25519_point_t P1[1], P2[1];
    ulong it = iters/20 ? iters/20 : 1;
    long d = fd_log_wallclock();
    uchar * volatile ppub = pub;
    for( ulong i=0; i<it; i++ ) { fd_ed25519_point_frombytes_2x( P1, ppub, P2, ppub ); }
    d = fd_log_wallclock()-d; sink += (ulong)P1->P0[0];
    printf( "decode2 %10.4f ns/call  (%lu iters)\n", (double)d/(double)it, it );
  }
  if( !strcmp(what,"pow") || !strcmp(what,"all") ) {
    ulong it = iters/50 ? iters/50 : 1;
    long d = fd_log_wallclock();
    for( ulong i=0; i<it; i++ ) fd_f25519_pow22523( fr, pfa );
    d = fd_log_wallclock()-d; sink += (ulong)fr->el[0];
    printf( "pow     %10.4f ns/call  (%lu iters)\n", (double)d/(double)it, it );
  }
  if( !strcmp(what,"pow2seq") || !strcmp(what,"all") ) {
    /* Two independent pow chains, done sequentially (status quo). */
    fd_f25519_t r2[1];
    ulong it = iters/50 ? iters/50 : 1;
    long d = fd_log_wallclock();
    for( ulong i=0; i<it; i++ ) { fd_f25519_pow22523( fr, pfa ); fd_f25519_pow22523( r2, pfb ); }
    d = fd_log_wallclock()-d; sink += (ulong)fr->el[0] + (ulong)r2->el[0];
    printf( "pow2seq %10.4f ns/pair (%lu iters)\n", (double)d/(double)it, it );
  }
  if( !strcmp(what,"sqr2il") || !strcmp(what,"all") ) {
    /* Two independent sqr chains interleaved — probes latency headroom. */
    fd_f25519_t a0[1], a1[1];
    fd_f25519_set( a0, pfa ); fd_f25519_set( a1, pfb );
    long d = fd_log_wallclock();
    for( ulong i=0; i<iters; i++ ) { fd_f25519_sqr( a0, a0 ); fd_f25519_sqr( a1, a1 ); }
    d = fd_log_wallclock()-d; sink += (ulong)a0->el[0] + (ulong)a1->el[0];
    printf( "sqr2il  %10.4f ns/pair (%lu iters)\n", (double)d/(double)iters, iters );
  }
  if( !strcmp(what,"pow2") || !strcmp(what,"all") ) {
    /* Correctness check vs 2 separate pow22523. */
    fd_f25519_t e1[1], e2[1], g1[1], g2[1];
    fd_f25519_pow22523( e1, fa ); fd_f25519_pow22523( e2, fb );
    fd_f25519_pow22523_2( g1, fa, g2, fb );
    if( memcmp( e1, g1, sizeof(fd_f25519_t) ) || memcmp( e2, g2, sizeof(fd_f25519_t) ) ) {
      printf( "pow2 CORRECTNESS FAIL\n" );
    }
    fd_f25519_t r2[1];
    ulong it = iters/50 ? iters/50 : 1;
    long d = fd_log_wallclock();
    for( ulong i=0; i<it; i++ ) fd_f25519_pow22523_2( fr, pfa, r2, pfb );
    d = fd_log_wallclock()-d; sink += (ulong)fr->el[0] + (ulong)r2->el[0];
    printf( "pow2    %10.4f ns/pair (%lu iters)\n", (double)d/(double)it, it );
  }
  if( !strcmp(what,"diff") ) {
    /* Differential correctness: decode2 (QUAD path) must agree with two
       independent single decodes over many random 32-byte strings,
       including invalid points (no square root). */
    ulong nfail=0, nok=0, ninv=0;
    for( ulong i=0; i<iters; i++ ) {
      uchar b1[32], b2[32];
      rand_bytes( rng, b1, 32 ); rand_bytes( rng, b2, 32 );
      fd_ed25519_point_t A2[1], B2[1], A1[1], B1[1];
      int r2 = fd_ed25519_point_frombytes_2x( A2, b1, B2, b2 );
      int e1 = ( fd_ed25519_point_frombytes( A1, b1 )==NULL );
      int e2 = ( fd_ed25519_point_frombytes( B1, b2 )==NULL );
      int exp = e1 ? -1 : (e2 ? -2 : 0);
      if( r2 != exp ) { nfail++; if(nfail<5) printf("  rc mismatch i=%lu got=%d exp=%d\n", i, r2, exp); continue; }
      if( exp==0 ) {
        uchar oa[32], ob[32], sa[32], sb[32];
        fd_ed25519_point_tobytes( oa, A2 ); fd_ed25519_point_tobytes( ob, B2 );
        fd_ed25519_point_tobytes( sa, A1 ); fd_ed25519_point_tobytes( sb, B1 );
        if( memcmp(oa,sa,32) || memcmp(ob,sb,32) ) { nfail++; if(nfail<5) printf("  pt mismatch i=%lu\n", i); }
        else nok++;
      } else ninv++;
    }
    printf( "diff: ok=%lu invalid=%lu FAIL=%lu (of %lu)\n", nok, ninv, nfail, iters );
  }
  if( !strcmp(what,"qsqr") || !strcmp(what,"all") ) {
    /* QUAD sqr chain latency: 4 field elements per instruction. Ceiling for
       a QUAD-packed pow22523 (which would do 250 of these + reduce). */
    FD_R52X5_QUAD_DECL( Q );
    Q0 = wl( (long)fa->el[0], (long)fb->el[0], (long)fa->el[0], (long)fb->el[0] );
    Q1 = wl( (long)fa->el[1], (long)fb->el[1], (long)fa->el[1], (long)fb->el[1] );
    Q2 = wl( (long)fa->el[2], (long)fb->el[2], (long)fa->el[2], (long)fb->el[2] );
    Q3 = wl( (long)fa->el[3], (long)fb->el[3], (long)fa->el[3], (long)fb->el[3] );
    Q4 = wl( (long)fa->el[4], (long)fb->el[4], (long)fa->el[4], (long)fb->el[4] );
    long d = fd_log_wallclock();
    for( ulong i=0; i<iters; i++ ) {
      FD_R52X5_QUAD_SQR_FAST( Q, Q ); FD_R52X5_QUAD_REDUCE( Q, Q );
      __asm__ volatile( "" : "+v"(Q0), "+v"(Q1), "+v"(Q2), "+v"(Q3), "+v"(Q4) );
    }
    d = fd_log_wallclock()-d; sink += (ulong)Q0[0];
    printf( "qsqr    %10.4f ns/call  (%lu iters)\n", (double)d/(double)iters, iters );
  }
  if( !strcmp(what,"verify") || !strcmp(what,"all") ) {
    ulong it = iters/20 ? iters/20 : 1;
    long d = fd_log_wallclock();
    for( ulong i=0; i<it; i++ ) sink += (ulong)fd_ed25519_verify( msg, 512UL, sig, pub, sha );
    d = fd_log_wallclock()-d;
    printf( "verify  %10.4f ns/call  (%lu iters)\n", (double)d/(double)it, it );
  }
  if( !strcmp(what,"dsm2il") || !strcmp(what,"all") ) {
    /* Two independent double-scalar-muls interleaved — probes whether the
       dsm accumulator chain has latency headroom (i.e. batch throughput). */
    fd_ed25519_point_t R0[1], R1[1];
    ulong it = iters/20 ? iters/20 : 1;
    long d = fd_log_wallclock();
    for( ulong i=0; i<it; i++ ) {
      fd_ed25519_double_scalar_mul_base( R0, n1, pA, n2 );
      fd_ed25519_double_scalar_mul_base( R1, n2, pB, n1 );
    }
    d = fd_log_wallclock()-d; sink += (ulong)R0->P0[0] + (ulong)R1->P0[0];
    printf( "dsm2il  %10.4f ns/pair (%lu iters)\n", (double)d/(double)it, it );
  }
  if( !strcmp(what,"verify_batch") || !strcmp(what,"all") ) {
    /* Batch of BN sigs via the library batch API (currently naive loop). */
    enum { BN=8 };
    uchar pubs[BN*32], sigs[BN*64], prvs[32];
    fd_sha512_t * shas[BN];
    for( int j=0; j<BN; j++ ) {
      shas[j]=sha; rand_bytes( rng, prvs, 32 );
      fd_ed25519_public_from_private( pubs+32*j, prvs, sha );
      fd_ed25519_sign( sigs+64*j, msg, 512UL, pubs+32*j, prvs, sha );
    }
    ulong it = iters/20 ? iters/20 : 1;
    long d = fd_log_wallclock();
    for( ulong i=0; i<it; i++ ) sink += (ulong)fd_ed25519_verify_batch_single_msg( msg, 512UL, sigs, pubs, shas, BN );
    d = fd_log_wallclock()-d;
    printf( "vbatch8 %10.4f ns/sig  (%lu iters)\n", (double)d/(double)it/BN, it );
  }

  FD_COMPILER_FORGET( sink );
  fd_sha512_delete( fd_sha512_leave( sha ) );
  fd_rng_delete( fd_rng_leave( rng ) );
  fd_halt();
  return (int)(sink & 0);
}

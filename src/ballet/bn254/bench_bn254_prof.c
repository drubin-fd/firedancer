/* bench_bn254_prof.c — focused profiling harness for the bn254 pairing.
   Usage: bench_bn254_prof <what> <iters>
   what in { fpmul, fpsqr, fp2mul, fp2sqr, fp12mul, fp12sqr, miller,
             finalexp, pairing, all }

   We include fd_bn254_field_inl.h directly to reach the static-inline
   Fp/Fp2 ops; miller_loop/final_exp/fp12_mul are real symbols in libfd_ballet. */

#include "fd_bn254_field_inl.h"
#include "../hex/fd_hex.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

int
main( int argc, char ** argv ) {
  fd_boot( &argc, &argv );
  char const * what  = argc>1 ? argv[1] : "all";
  ulong        iters = argc>2 ? strtoul( argv[2], NULL, 0 ) : 100000UL;

  /* First 192 bytes of test[0] (big-endian): one valid G1+G2 pair. */
  static const char pair_be[] =
    "18b18acfb4c2c30276db5411368e7185b311dd124691610c5d3b74034e093dc9"
    "063c909c4720840cb5134cb9f59fa749755796819658d32efc0d288198f37266"
    "07c2b7f58a84bd6145f00c9c2bc0bb1a187f20ff2c92963a88019e7c6a014eed"
    "06614e20c147e940f2d70da3f74c9a17df361706a4485c742bd6788478fa17d7"
    "2243525c5efd4b9c3d3c45ac0ca3fe4dd85e830a4ce6b65fa1eeaee202839703"
    "301d1d33be6da8e509df21cc35964723180eed7532537db9ae5e7d48f195c915";
  uchar in[192];
  fd_hex_decode( in, pair_be, 192 );

  fd_bn254_g1_t p[1];
  fd_bn254_g2_t q[1];
  /* on-curve load (subgroup membership irrelevant for timing) */
  int g1ok = !!fd_bn254_g1_frombytes_internal( p, &in[0],  1 );
  int g2ok = !!fd_bn254_g2_frombytes_internal( q, &in[64], 1 );
  if( !g1ok || !g2ok ) { printf("load: g1=%d g2=%d\n", g1ok, g2ok ); return 1; }

  /* field inputs from the loaded (Montgomery-domain) coords */
  fd_bn254_fp_t  fa[1], fb[1], fr[1];  *fa = p->X; *fb = p->Y;
  fd_bn254_fp2_t f2a[1], f2b[1], f2r[1]; *f2a = q->X; *f2b = q->Y;

  /* fp12 inputs: use a real Miller-loop output so values are representative */
  fd_bn254_fp12_t A[1], B[1], R[1];
  fd_bn254_miller_loop( A, p, q, 1 );
  fd_bn254_miller_loop( B, p, q, 1 );

  volatile fd_bn254_fp_t  * pfb = fb;
  volatile fd_bn254_fp2_t * p2b = f2b;
  ulong sink = 0;

  if( !strcmp(what,"addsubchk") ) {
    /* Differential: hand-tuned fp_add/fp_sub vs fiat over random + edge
       inputs (0, p-1, p-2, near-p values). */
    extern const fd_bn254_fp_t fd_bn254_const_p[1];
    ulong fails=0, n=0;
    fd_bn254_fp_t x[1], y[1], r1[1], r2[1];
    /* seed with structured edge values then random-walk */
    *x = *fd_bn254_const_p; x->limbs[0]-=1; /* p-1 */
    *y = *fd_bn254_const_p; y->limbs[0]-=2; /* p-2 */
    for( ulong i=0;i<5000000;i++){
      fiat_bn254_add( r1->limbs, x->limbs, y->limbs );
      fd_bn254_fp_add( r2, x, y );
      if( memcmp(r1,r2,32) ){ fails++; if(fails<3) printf("  add mismatch\n"); }
      fiat_bn254_sub( r1->limbs, x->limbs, y->limbs );
      fd_bn254_fp_sub( r2, x, y );
      if( memcmp(r1,r2,32) ){ fails++; if(fails<3) printf("  sub mismatch\n"); }
      n++;
      /* advance: y = add(x,y) reduced, x = sub result — stays < p */
      fd_bn254_fp_add( x, x, r2 );
      fd_bn254_fp_sub( y, y, x );
    }
    printf("addsubchk: n=%lu fails=%lu\n", n, fails);
    fd_halt(); return 0;
  }
  if( !strcmp(what,"lazychk") ) {
    /* Verify fp_mul(a+b_lazy, c) == fp_mul((a+b) mod p, c) for many inputs,
       i.e. CIOS tolerates inputs in [0, 2p). */
    ulong fails=0;
    fd_bn254_fp_t acc[1]; *acc=*fa;
    for( ulong i=0;i<2000000;i++){
      fd_bn254_fp_t s1[1], s2[1], m1[1], m2[1];
      fd_bn254_fp_add_lazy( s1, acc, fb );   /* in [0,2p) */
      fd_bn254_fp_add     ( s2, acc, fb );   /* reduced */
      fd_bn254_fp_mul( m1, s1, fb );
      fd_bn254_fp_mul( m2, s2, fb );
      if( memcmp(m1,m2,32) ) fails++;
      /* also check squaring path & that lazy sum used as both args works */
      fd_bn254_fp_mul( m1, s1, s1 );
      fd_bn254_fp_mul( m2, s2, s2 );
      if( memcmp(m1,m2,32) ) fails++;
      *acc = *m2;
    }
    printf("lazychk: fails=%lu\n", fails);
    fd_halt(); return 0;
  }

# define BENCH(name, setup, body, it) do {                          \
    if( !strcmp(what,name) || !strcmp(what,"all") ) {               \
      setup;                                                        \
      long d = fd_log_wallclock();                                 \
      for( ulong i=0;i<(ulong)(it);i++){ body; }                    \
      d = fd_log_wallclock()-d;                                     \
      printf( "%-9s %10.4f ns/call  (%lu iters)\n", name,          \
              (double)d/(double)(ulong)(it), (ulong)(it) );         \
    } } while(0)

  /* throughput: two independent chains interleaved */
  if( !strcmp(what,"fpmul_t") || !strcmp(what,"all") ) {
    fd_bn254_fp_t x0[1],x1[1],x2[1],x3[1]; *x0=*fa;*x1=*fb;*x2=*fa;*x3=*fb;
    long d=fd_log_wallclock();
    for(ulong i=0;i<iters*10;i++){ fd_bn254_fp_mul(x0,x0,(fd_bn254_fp_t*)pfb); fd_bn254_fp_mul(x1,x1,(fd_bn254_fp_t*)pfb); fd_bn254_fp_mul(x2,x2,(fd_bn254_fp_t*)pfb); fd_bn254_fp_mul(x3,x3,(fd_bn254_fp_t*)pfb); }
    d=fd_log_wallclock()-d; sink+=x0->limbs[0]+x1->limbs[0]+x2->limbs[0]+x3->limbs[0];
    printf("fpmul_t   %10.4f ns/call  (4 indep chains)\n", (double)d/(double)(iters*10*4));
  }
  if( !strcmp(what,"fpadd") || !strcmp(what,"all") ) {
    fd_bn254_fp_t x0[1]; *x0=*fa;
    long d=fd_log_wallclock();
    for(ulong i=0;i<iters*10;i++){ fd_bn254_fp_add(x0,x0,(fd_bn254_fp_t*)pfb); }
    d=fd_log_wallclock()-d; sink+=x0->limbs[0];
    printf("fpadd     %10.4f ns/call\n", (double)d/(double)(iters*10));
  }
  if( !strcmp(what,"fpadd_lazy") || !strcmp(what,"all") ) {
    /* subtract p each iter to keep bounded; measures raw add cost */
    fd_bn254_fp_t x0[1]; *x0=*fa;
    long d=fd_log_wallclock();
    for(ulong i=0;i<iters*10;i++){ fd_bn254_fp_add_lazy(x0,fa,(fd_bn254_fp_t*)pfb); }
    d=fd_log_wallclock()-d; sink+=x0->limbs[0];
    printf("fpadd_lazy %10.4f ns/call\n", (double)d/(double)(iters*10));
  }
  BENCH("xi",   *f2r=*f2a, (fd_bn254_fp2_mul_by_xi(f2r,f2r), sink+=f2r->el[0].limbs[0]), iters*5);
  BENCH("fp2add",*f2r=*f2a,(fd_bn254_fp2_add(f2r,f2r,(fd_bn254_fp2_t*)p2b), sink+=f2r->el[0].limbs[0]), iters*5);
  /* latency chains where possible (fr depends on prior) */
  BENCH("fpmul",  *fr=*fa, (fd_bn254_fp_mul(fr,fr,(fd_bn254_fp_t*)pfb),   sink+=fr->limbs[0]), iters*10);
  BENCH("fpsqr",  *fr=*fa, (fd_bn254_fp_sqr(fr,fr),                       sink+=fr->limbs[0]), iters*10);
  BENCH("fp2mul", *f2r=*f2a,(fd_bn254_fp2_mul(f2r,f2r,(fd_bn254_fp2_t*)p2b),sink+=f2r->el[0].limbs[0]), iters*5);
  BENCH("fp2sqr", *f2r=*f2a,(fd_bn254_fp2_sqr(f2r,f2r),                   sink+=f2r->el[0].limbs[0]), iters*5);
  BENCH("fp12mul",(void)0, (fd_bn254_fp12_mul(R,A,B), sink+=R->el[0].el[0].el[0].limbs[0], A->el[0].el[0].el[0].limbs[0]^=(sink&1)), iters);
  BENCH("fp12sqr",(void)0, (fd_bn254_fp12_sqr(R,A),   sink+=R->el[0].el[0].el[0].limbs[0], A->el[0].el[0].el[0].limbs[0]^=(sink&1)), iters);
  BENCH("miller", (void)0, (fd_bn254_miller_loop(R,p,q,1),   sink+=R->el[0].el[0].el[0].limbs[0]), iters/10?iters/10:1);
  BENCH("finalexp",(void)0,(fd_bn254_final_exp(R,A),         sink+=R->el[0].el[0].el[0].limbs[0]), iters/10?iters/10:1);
  BENCH("pairing",(void)0, (fd_bn254_final_exp(R,fd_bn254_miller_loop(A,p,q,1)), sink+=R->el[0].el[0].el[0].limbs[0]), iters/20?iters/20:1);

  FD_COMPILER_FORGET( sink );
  fd_halt();
  return (int)(sink & 0);
}

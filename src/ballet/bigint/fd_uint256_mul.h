#ifndef HEADER_fd_src_ballet_bigint_fd_uint256_h
#error "Do not include this directly; use fd_uint256.h"
#endif

/* Implementation of uint256 Montgomery mul.

   TODOs:
   - efficient sqr, Alg. 5 https://eprint.iacr.org/2022/1400
   - regular CIOS (the current impl *probably* won't work for secp256k1/r1)

   This is used under the hood to implement:
   - bn254 field arithmetic
   - bn254 scalar field arithmetic
   - (TODO) ed25519 scalar field arithmetic
   - (TODO) secp256k1 field and scalar arithmetic
   - (TODO) secp256r1 field and scalar arithmetic
   - ...
 */

#define INLINE static inline __attribute__((always_inline))

#ifdef FD_USING_GCC
#define OPTIMIZE __attribute__((optimize("unroll-loops")))
#else
#define OPTIMIZE
#endif

#if FD_HAS_X86
#include <x86intrin.h>
#endif

INLINE void
fd_ulong_sub_borrow(
    ulong * r,   /* out (r=a-b) */
    int *   b,   /* out borrow flag */
    ulong   a0,
    ulong   a1,
    int     bi   /* in borrow flag */
) {
# if FD_HAS_X86
  *b = (uchar)_subborrow_u64( (uchar)bi, a0, a1, (unsigned long long *)r );
# else
  a1 += !!bi;
  *r = a0 - a1;
  *b = a0 < a1;
# endif
}

#if FD_HAS_INT128

INLINE fd_uint256_t *
fd_uint256_add(fd_uint256_t *       r,
               fd_uint256_t const * a,
               fd_uint256_t const * b ) {
  uint128 s;
  uchar   c = 0;
  s = (uint128)a->limbs[0] + b->limbs[0];      r->limbs[0] = (ulong)s; c = (uchar)(s >> 64);
  s = (uint128)a->limbs[1] + b->limbs[1] + c;  r->limbs[1] = (ulong)s; c = (uchar)(s >> 64);
  s = (uint128)a->limbs[2] + b->limbs[2] + c;  r->limbs[2] = (ulong)s; c = (uchar)(s >> 64);
  s = (uint128)a->limbs[3] + b->limbs[3] + c;  r->limbs[3] = (ulong)s;
  return r;
}

/* fd_uint256_mul_mod_p computes r = a * b mod p, using the CIOS method.
   r, a, b are in Montgomery representation (p is not).

   Fully unrolled CIOS Montgomery multiplication (Alg. 2 from
   https://eprint.iacr.org/2022/1400).  Works when p < 2^255
   (precisely, p->limbs[3] < (2^64-1)/2 - 1).

   On x86-64 with ADX+BMI2, uses inline assembly with:
   - MULX for widening multiply (doesn't touch flags)
   - ADCX (CF carry chain) + ADOX (OF carry chain) for interleaved
     dual carry propagation
   This allows the CPU to execute multiplies and adds in parallel.

   Branchless final conditional subtraction using CMOV.

   This function is intended to be wrapped into a fd_<field>_mul( r, a, b ).
   Experimentally we found that:
   1. We have to force inlining for this function, otherwise compilers tend to reuse
      the function, introducing overhead.
   2. In GCC, we have to force loop unrolling optimization *in the outer fd_<field>_mul()*
      function, otherwise performance degrades significantly.
      For this we added the macro FD_UINT256_FP_MUL_IMPL. */

INLINE fd_uint256_t *
fd_uint256_mul_mod_p( fd_uint256_t *       r,
                      fd_uint256_t const * a,
                      fd_uint256_t const * b,
                      fd_uint256_t const * p,
                      ulong const          p_inv ) {

  /* The CIOS algorithm maintains t[0..3] across 4 iterations.
     Each iteration:
       1. t += a * b[i]  (with carry c0)
       2. m = t[0] * p_inv  (mod 2^64)
       3. t = (t + m*p) >> 64  (with carry c1)
       4. t[3] = c0 + c1

     We use MULX+ADCX+ADOX to interleave two independent carry chains:
     - CF chain (ADCX): adds the lo part of each multiply to t[j]
     - OF chain (ADOX): adds the hi part of the previous multiply

     MULX %src: RDX * src -> hi:lo  (no flags touched)
     ADCX dst, src: dst += src + CF -> CF  (OF untouched)
     ADOX dst, src: dst += src + OF -> OF  (CF untouched) */

  ulong t0, t1, t2, t3;
  ulong hi, lo, m, c0, zero;

  t0 = 0; t1 = 0; t2 = 0; t3 = 0;
  zero = 0;

  /* CIOS_ITER: One iteration of CIOS Montgomery multiplication.
     Uses MULX+ADCX+ADOX for dual carry chains (AT&T syntax).

     MULX (BMI2): rdx * src -> hi:lo without touching flags.
     ADCX (ADX):  dst += src + CF, updates CF only.
     ADOX (ADX):  dst += src + OF, updates OF only.

     The interleaving of ADCX (CF chain) and ADOX (OF chain) allows
     the CPU to propagate two independent carry chains in parallel.

     The T0..T3 parameters are register names for the accumulator,
     rotated between iterations to avoid MOV instructions for the shift.

     Step 1: t += a * b[i]  (carry out -> c0)
     Step 2: m = t[0] * p_inv
     Step 3: t = (t + m*p) >> 64  (shift by writing to rotated regs) */

  #define CIOS_ITER(BI, T0, T1, T2, T3, NT0, NT1, NT2, NT3)                      \
    /* Step 1: t += a * b[i] */                                                   \
    "movq " BI ", %%rdx\n\t"                                                      \
    "xorl %k[zero], %k[zero]\n\t"                                                 \
                                                                                  \
    "mulx %[a0], %[lo], %[hi]\n\t"                                                \
    "adcx %[lo], " T0 "\n\t"                                                      \
                                                                                  \
    "mulx %[a1], %[lo], %[c0]\n\t"                                                \
    "adox %[hi], " T1 "\n\t"                                                      \
    "adcx %[lo], " T1 "\n\t"                                                      \
                                                                                  \
    "mulx %[a2], %[lo], %[hi]\n\t"                                                \
    "adox %[c0], " T2 "\n\t"                                                      \
    "adcx %[lo], " T2 "\n\t"                                                      \
                                                                                  \
    "mulx %[a3], %[lo], %[c0]\n\t"                                                \
    "adox %[hi], " T3 "\n\t"                                                      \
    "adcx %[lo], " T3 "\n\t"                                                      \
                                                                                  \
    "adox %[zero], %[c0]\n\t"                                                     \
    "adcx %[zero], %[c0]\n\t"                                                     \
                                                                                  \
    /* Step 2: m = t[0] * p_inv */                                                \
    "movq " T0 ", %%rdx\n\t"                                                      \
    "imulq %[pinv], %%rdx\n\t"                                                    \
                                                                                  \
    /* Step 3: t = (t + m*p) >> 64, results go into NT0..NT2 */                   \
    "xorl %k[zero], %k[zero]\n\t"                                                 \
                                                                                  \
    "mulx %[p0], %[lo], %[hi]\n\t"                                                \
    "adcx " T0 ", %[lo]\n\t"                  /* lo += t0 (discarded) */          \
                                                                                  \
    "mulx %[p1], %[lo], %[m]\n\t"                                                 \
    "adox %[hi], " T1 "\n\t"                                                      \
    "adcx %[lo], " T1 "\n\t"                                                      \
    /* T1 is now the new t[0] = NT0 */                                            \
                                                                                  \
    "mulx %[p2], %[lo], %[hi]\n\t"                                                \
    "adox %[m],  " T2 "\n\t"                                                      \
    "adcx %[lo], " T2 "\n\t"                                                      \
    /* T2 is now the new t[1] = NT1 */                                            \
                                                                                  \
    "mulx %[p3], %[lo], %[m]\n\t"                                                 \
    "adox %[hi], " T3 "\n\t"                                                      \
    "adcx %[lo], " T3 "\n\t"                                                      \
    /* T3 is now the new t[2] = NT2 */                                            \
                                                                                  \
    "adox %[zero], %[m]\n\t"                                                      \
    "adcx %[zero], %[m]\n\t"                                                      \
    "addq %[m], %[c0]\n\t"                                                        \
    /* c0 is now the new t[3] = NT3 */

  /* After step 3, the old T1,T2,T3 hold the new t[0],t[1],t[2] (shifted),
     and c0 holds the new t[3].  We MOV c0 into the freed T0 register and
     rotate the register names.  This is 1 MOV per iteration instead of 3. */

  #define CIOS_ITER_FINAL(T0)                                                     \
    "movq %[c0], " T0 "\n\t"

  __asm__ volatile (
    /* Iter 0: t0=t0, t1=t1, t2=t2, t3=t3 */
    /* After: new t0=t1, t1=t2, t2=t3, t3=t0(=c0) */
    CIOS_ITER("%[b0]", "%[t0]","%[t1]","%[t2]","%[t3]",  "%[t1]","%[t2]","%[t3]","%[t0]")
    CIOS_ITER_FINAL("%[t0]")

    /* Iter 1: t0=t1, t1=t2, t2=t3, t3=t0 */
    /* After: new t0=t2, t1=t3, t2=t0, t3=t1(=c0) */
    CIOS_ITER("%[b1]", "%[t1]","%[t2]","%[t3]","%[t0]",  "%[t2]","%[t3]","%[t0]","%[t1]")
    CIOS_ITER_FINAL("%[t1]")

    /* Iter 2: t0=t2, t1=t3, t2=t0, t3=t1 */
    /* After: new t0=t3, t1=t0, t2=t1, t3=t2(=c0) */
    CIOS_ITER("%[b2]", "%[t2]","%[t3]","%[t0]","%[t1]",  "%[t3]","%[t0]","%[t1]","%[t2]")
    CIOS_ITER_FINAL("%[t2]")

    /* Iter 3: t0=t3, t1=t0, t2=t1, t3=t2 */
    /* After: new t0=t0, t1=t1, t2=t2, t3=t3(=c0) - back to original! */
    CIOS_ITER("%[b3]", "%[t3]","%[t0]","%[t1]","%[t2]",  "%[t0]","%[t1]","%[t2]","%[t3]")
    CIOS_ITER_FINAL("%[t3]")

    : [t0] "+&r" (t0), [t1] "+&r" (t1), [t2] "+&r" (t2), [t3] "+&r" (t3),
      [hi] "=&r" (hi), [lo] "=&r" (lo), [m] "=&r" (m), [c0] "=&r" (c0),
      [zero] "+&r" (zero)
    : [a0] "m" (a->limbs[0]), [a1] "m" (a->limbs[1]),
      [a2] "m" (a->limbs[2]), [a3] "m" (a->limbs[3]),
      [b0] "m" (b->limbs[0]), [b1] "m" (b->limbs[1]),
      [b2] "m" (b->limbs[2]), [b3] "m" (b->limbs[3]),
      [p0] "m" (p->limbs[0]), [p1] "m" (p->limbs[1]),
      [p2] "m" (p->limbs[2]), [p3] "m" (p->limbs[3]),
      [pinv] "r" (p_inv)
    : "rdx", "cc"
  );

  #undef CIOS_ITER
  #undef CIOS_ITER_FINAL

  /* Branchless conditional subtraction: if t >= p, return t - p.
     Compute s = t - p using SUB/SBB chain, then CMOV to select. */
  {
    ulong s0, s1, s2, s3;
    __asm__ volatile (
      "movq %[t0], %[s0]\n\t"
      "subq %[p0], %[s0]\n\t"
      "movq %[t1], %[s1]\n\t"
      "sbbq %[p1], %[s1]\n\t"
      "movq %[t2], %[s2]\n\t"
      "sbbq %[p2], %[s2]\n\t"
      "movq %[t3], %[s3]\n\t"
      "sbbq %[p3], %[s3]\n\t"
      "cmovc %[t0], %[s0]\n\t"
      "cmovc %[t1], %[s1]\n\t"
      "cmovc %[t2], %[s2]\n\t"
      "cmovc %[t3], %[s3]\n\t"
      : [s0] "=&r" (s0), [s1] "=&r" (s1), [s2] "=&r" (s2), [s3] "=&r" (s3)
      : [t0] "r" (t0), [t1] "r" (t1), [t2] "r" (t2), [t3] "r" (t3),
        [p0] "m" (p->limbs[0]), [p1] "m" (p->limbs[1]),
        [p2] "m" (p->limbs[2]), [p3] "m" (p->limbs[3])
      : "cc"
    );
    r->limbs[0] = s0;
    r->limbs[1] = s1;
    r->limbs[2] = s2;
    r->limbs[3] = s3;
  }

  return r;
}

#else /* !FD_HAS_INT128 -- fallback, not optimized */

/* Fallback uint256 add without uint128, using explicit carry tracking. */
INLINE fd_uint256_t *
fd_uint256_add(fd_uint256_t *       r,
               fd_uint256_t const * a,
               fd_uint256_t const * b ) {
  ulong s;
  uchar c = 0, c2;
  s = a->limbs[0] + b->limbs[0];     c  = (uchar)(s < a->limbs[0]);                                r->limbs[0] = s;
  s = a->limbs[1] + b->limbs[1];     c2 = (uchar)(s < a->limbs[1]); s += c; c2 |= (uchar)(s < c);  r->limbs[1] = s; c = c2;
  s = a->limbs[2] + b->limbs[2];     c2 = (uchar)(s < a->limbs[2]); s += c; c2 |= (uchar)(s < c);  r->limbs[2] = s; c = c2;
  s = a->limbs[3] + b->limbs[3] + c; r->limbs[3] = s;
  return r;
}

/* Non-INT128 fd_uint256_mul_mod_p uses old helper-based approach. */

INLINE void
fd_ulong_mul128( ulong * l, ulong * h, ulong const a, ulong const b ) {
  ulong lo_lo = (a & 0xFFFFFFFF) * (b & 0xFFFFFFFF);
  ulong hi_lo = (a >> 32)        * (b & 0xFFFFFFFF);
  ulong lo_hi = (a & 0xFFFFFFFF) * (b >> 32);
  ulong hi_hi = (a >> 32)        * (b >> 32);
  ulong cross = (lo_lo >> 32) + (hi_lo & 0xFFFFFFFF) + lo_hi;
  ulong upper = (hi_lo >> 32) + (cross >> 32)        + hi_hi;
  *h = upper;
  *l = (cross << 32) | (lo_lo & 0xFFFFFFFF);
}

INLINE void
fd_ulong_vec_mul( ulong l[4], ulong h[4], ulong const a[4], ulong b ) {
  fd_ulong_mul128( &l[0], &h[0], a[0], b );
  fd_ulong_mul128( &l[1], &h[1], a[1], b );
  fd_ulong_mul128( &l[2], &h[2], a[2], b );
  fd_ulong_mul128( &l[3], &h[3], a[3], b );
}

INLINE void
fd_ulong_add_carry4( ulong *l, uchar *h, ulong a0, ulong a1, ulong a2, uchar a3 ) {
  ulong r0 = a0 + a1;
  uchar c0 = r0 < a0;
  ulong r1 = a2 + a3;
  uchar c1 = r1 < a2;
  *l = r0 + r1;
  *h = (uchar)((*l < r0) + c0 + c1);
}

INLINE fd_uint256_t *
fd_uint256_mul_mod_p( fd_uint256_t *       r,
                      fd_uint256_t const * a,
                      fd_uint256_t const * b,
                      fd_uint256_t const * p,
                      ulong const          p_inv ) {
  ulong FD_ALIGNED t[4] = { 0 };
  ulong FD_ALIGNED u[4];
  ulong FD_ALIGNED h[4];
  ulong FD_ALIGNED l[4];
  uchar c0, c1;
  ulong tmp;
  ulong m;

  for( int i=0; i<4; i++ ) {
    fd_ulong_vec_mul( l, u, a->limbs, b->limbs[i] );
    fd_ulong_add_carry4( &t[0], &c0, t[0], l[0], 0, 0 );
    fd_ulong_add_carry4( &t[1], &c0, t[1], l[1], u[0], c0 );
    fd_ulong_add_carry4( &t[2], &c0, t[2], l[2], u[1], c0 );
    fd_ulong_add_carry4( &t[3], &c0, t[3], l[3], u[2], c0 );

    m = t[0] * p_inv;

    fd_ulong_vec_mul( l, h, p->limbs, m );
    fd_ulong_add_carry4( &tmp,  &c1, t[0], l[0], 0, 0 );
    fd_ulong_add_carry4( &t[0], &c1, t[1], l[1], h[0], c1 );
    fd_ulong_add_carry4( &t[1], &c1, t[2], l[2], h[1], c1 );
    fd_ulong_add_carry4( &t[2], &c1, t[3], l[3], h[2], c1 );
    t[3] = u[3] + h[3] + c0 + c1;
  }

  r->limbs[0] = t[0];
  r->limbs[1] = t[1];
  r->limbs[2] = t[2];
  r->limbs[3] = t[3];

  /* Branchless conditional subtraction */
  int borrow = 0;
  ulong s0, s1, s2, s3;
  fd_ulong_sub_borrow( &s0, &borrow, r->limbs[0], p->limbs[0], borrow );
  fd_ulong_sub_borrow( &s1, &borrow, r->limbs[1], p->limbs[1], borrow );
  fd_ulong_sub_borrow( &s2, &borrow, r->limbs[2], p->limbs[2], borrow );
  fd_ulong_sub_borrow( &s3, &borrow, r->limbs[3], p->limbs[3], borrow );

  ulong mask = (ulong)( -(long)borrow );
  r->limbs[0] = (r->limbs[0] & mask) | (s0 & ~mask);
  r->limbs[1] = (r->limbs[1] & mask) | (s1 & ~mask);
  r->limbs[2] = (r->limbs[2] & mask) | (s2 & ~mask);
  r->limbs[3] = (r->limbs[3] & mask) | (s3 & ~mask);

  return r;
}

#endif /* FD_HAS_INT128 */

/* FD_UINT256_FP_MUL_IMPL macro to properly implement Fp mul based on
   fd_uint256_mul_mod_p().
   In GCC we need to explicitly force loop unroll. */
#define FD_UINT256_FP_MUL_IMPL(fp, p, p_inv)          \
  static inline fp ## _t * OPTIMIZE                   \
  fp ## _mul( fp ## _t * r,                           \
              fp ## _t const * a,                     \
              fp ## _t const * b ) {                  \
    return fd_uint256_mul_mod_p( r, a, b, p, p_inv ); \
  }

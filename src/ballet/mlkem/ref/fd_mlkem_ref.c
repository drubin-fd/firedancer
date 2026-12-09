#include "../fd_mlkem_private.h"

/* FIPS 203 Appendix A: zeta^BitRev_7(i) mod 3329 for i in 0..127 */

static short const fd_mlkem_zetas[ 128 ] = {
     1, 1729, 2580, 3289, 2642,  630, 1897,  848,
  1062, 1919,  193,  797, 2786, 3260,  569, 1746,
   296, 2447, 1339, 1476, 3046,   56, 2240, 1333,
  1426, 2094,  535, 2882, 2393, 2879, 1974,  821,
   289,  331, 3253, 1756, 1197, 2304, 2277, 2055,
   650, 1977, 2513,  632, 2865,   33, 1320, 1915,
  2319, 1435,  807,  452, 1438, 2868, 1534, 2402,
  2647, 2617, 1481,  648, 2474, 3110, 1227,  910,
    17, 2761,  583, 2649, 1637,  723, 2288, 1100,
  1409, 2662, 3281,  233,  756, 2156, 3015, 3050,
  1703, 1651, 2789, 1789, 1847,  952, 1461, 2687,
   939, 2308, 2437, 2388,  733, 2337,  268,  641,
  1584, 2298, 2037, 3220,  375, 2549, 2090, 1645,
  1063,  319, 2773,  757, 2099,  561, 2466, 2594,
  2804, 1092,  403, 1026, 1143, 2150, 2775,  886,
  1722, 1212, 1874, 1029, 2110, 2935,  885, 2154,
};

static inline short
fd_mlkem_cmod_q( int x ) {
  int r = x % FD_MLKEM_Q;
  r += (r >> 31) & FD_MLKEM_Q;
  return (short)r;
}

static inline void
fd_mlkem_reduce( fd_mlkem_poly_t * p ) {
  for( ulong i=0UL; i<256UL; i++ ) {
    p->coeff[ i ] = fd_mlkem_cmod_q( (int)p->coeff[ i ] );
  }
}

static inline void
fd_mlkem_tomont( fd_mlkem_poly_t * p ) {
  (void)p;
}

/* FIPS 203 Algorithm 9: NTT */

static inline void
fd_mlkem_ntt( fd_mlkem_poly_t * p ) {
  ulong k = 1UL;
  for( ulong len=128UL; len>=2UL; len>>=1 ) {
    for( ulong start=0UL; start<256UL; start+=2UL*len ) {
      int zeta = (int)fd_mlkem_zetas[ k++ ];
      for( ulong j=start; j<start+len; j++ ) {
        int t = (zeta * (int)p->coeff[ j + len ]) % FD_MLKEM_Q;
        p->coeff[ j + len ] = (short)(((int)p->coeff[ j ] - t) % FD_MLKEM_Q);
        p->coeff[ j ]       = (short)(((int)p->coeff[ j ] + t) % FD_MLKEM_Q);
      }
    }
  }
  fd_mlkem_reduce( p );
}

/* FIPS 203 Algorithm 10: NTT^-1 */

static inline void
fd_mlkem_intt( fd_mlkem_poly_t * p ) {
  ulong k = 127UL;
  for( ulong len=2UL; len<=128UL; len<<=1 ) {
    for( ulong start=0UL; start<256UL; start+=2UL*len ) {
      int zeta = (int)fd_mlkem_zetas[ k-- ];
      for( ulong j=start; j<start+len; j++ ) {
        int t = (int)p->coeff[ j ];
        p->coeff[ j ]       = (short)((t + (int)p->coeff[ j + len ]) % FD_MLKEM_Q);
        p->coeff[ j + len ] = (short)((zeta * ((int)p->coeff[ j + len ] - t)) % FD_MLKEM_Q);
      }
    }
  }
  for( ulong j=0UL; j<256UL; j++ ) {
    p->coeff[ j ] = fd_mlkem_cmod_q( (int)p->coeff[ j ] * 3303 );
  }
}

/* FIPS 203 Algorithm 11 & 12: BaseCaseMultiply and MultiplyNTTs */

static inline void
fd_mlkem_mulcache_compute( fd_mlkem_mulcache_t *   cache,
                           fd_mlkem_poly_t const * p ) {
  for( ulong i=0UL; i<64UL; i++ ) {
    int gamma = (int)fd_mlkem_zetas[ 64UL + i ];
    cache->coeff[ 2UL*i       ] = (short)(((int)p->coeff[ 4UL*i + 1UL ] *  gamma) % FD_MLKEM_Q);
    cache->coeff[ 2UL*i + 1UL ] = (short)(((int)p->coeff[ 4UL*i + 3UL ] * -gamma) % FD_MLKEM_Q);
  }
}

static inline void
fd_mlkem_basemul_k3( fd_mlkem_poly_t *         r,
                     fd_mlkem_poly_t const     a[ 3 ],
                     fd_mlkem_poly_t const     b[ 3 ],
                     fd_mlkem_mulcache_t const b_cache[ 3 ] ) {
  for( ulong i=0UL; i<128UL; i++ ) {
    int acc0 = 0;
    int acc1 = 0;
    for( ulong l=0UL; l<3UL; l++ ) {
      int a0 = (int)a[ l ].coeff[ 2UL*i       ];
      int a1 = (int)a[ l ].coeff[ 2UL*i + 1UL ];
      int b0 = (int)b[ l ].coeff[ 2UL*i       ];
      int b1 = (int)b[ l ].coeff[ 2UL*i + 1UL ];
      int bt = (int)b_cache[ l ].coeff[ i ];
      acc0 += a0 * b0 + a1 * bt;
      acc1 += a0 * b1 + a1 * b0;
    }
    r->coeff[ 2UL*i       ] = fd_mlkem_cmod_q( acc0 );
    r->coeff[ 2UL*i + 1UL ] = fd_mlkem_cmod_q( acc1 );
  }
}

/* FIPS 203 Algorithms 5 & 6: ByteEncode_12 and ByteDecode_12 */

static inline void
fd_mlkem_tobytes( uchar                   out[ 384 ],
                  fd_mlkem_poly_t const * p ) {
  for( ulong i=0UL; i<128UL; i++ ) {
    ushort t0 = (ushort)p->coeff[ 2UL*i       ];
    ushort t1 = (ushort)p->coeff[ 2UL*i + 1UL ];
    out[ 3UL*i       ] = (uchar)(t0);
    out[ 3UL*i + 1UL ] = (uchar)((t0 >> 8) | (t1 << 4));
    out[ 3UL*i + 2UL ] = (uchar)(t1 >> 4);
  }
}

static inline void
fd_mlkem_frombytes( fd_mlkem_poly_t * r,
                    uchar const       in[ 384 ] ) {
  for( ulong i=0UL; i<128UL; i++ ) {
    ushort b0 = (ushort)in[ 3UL*i       ];
    ushort b1 = (ushort)in[ 3UL*i + 1UL ];
    ushort b2 = (ushort)in[ 3UL*i + 2UL ];
    r->coeff[ 2UL*i       ] = (short)( b0       | ((b1 & 0x0FU) << 8));
    r->coeff[ 2UL*i + 1UL ] = (short)((b1 >> 4) | ( b2          << 4));
  }
}

/* FIPS 203 Algorithm 7: SampleNTT */

static inline void
fd_mlkem_sample_ntt( fd_mlkem_poly_t * r,
                     uchar const       rho[ 32 ],
                     uchar             j,
                     uchar             i ) {
  ulong state[ 25 ] = {0};
  uchar * sb = (uchar *)state;
  fd_memcpy( sb, rho, 32UL );
  sb[ 32 ]                         = j;
  sb[ 33 ]                         = i;
  sb[ 34 ]                         = (uchar)0x1F;
  sb[ FD_MLKEM_SHAKE128_RATE-1UL ] = (uchar)0x80;

  ulong ctr = 0UL;
  while( ctr < 256UL ) {
    fd_keccak256_core( state );
    for( ulong off=0UL; off<FD_MLKEM_SHAKE128_RATE && ctr<256UL; off+=3UL ) {
      ushort d1 = (ushort)( (ushort)sb[ off ] | (((ushort)sb[ off+1UL ] & 0x0FU) << 8) );
      ushort d2 = (ushort)( ((ushort)sb[ off+1UL ] >> 4) | ((ushort)sb[ off+2UL ] << 4) );
      if( d1 < (ushort)FD_MLKEM_Q ) r->coeff[ ctr++ ] = (short)d1;
      if( d2 < (ushort)FD_MLKEM_Q && ctr < 256UL ) r->coeff[ ctr++ ] = (short)d2;
    }
  }
}

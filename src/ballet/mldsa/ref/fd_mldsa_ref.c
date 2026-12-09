#ifndef HEADER_fd_src_ballet_mldsa_ref_fd_mldsa_ref_c
#define HEADER_fd_src_ballet_mldsa_ref_fd_mldsa_ref_c

#include "../fd_mldsa_private.h"

/* FIPS 204 Appendix B: zeta^BitRev_8(m) mod 8380417 for m in 0..255
   (zetas[0] = 0 unused). */

static int const fd_mldsa_zetas[ 256 ] = {
        0, 4808194, 3765607, 3761513, 5178923, 5496691, 5234739, 5178987,
  7778734, 3542485, 2682288, 2129892, 3764867, 7375178,  557458, 7159240,
  5010068, 4317364, 2663378, 6705802, 4855975, 7946292,  676590, 7044481,
  5152541, 1714295, 2453983, 1460718, 7737789, 4795319, 2815639, 2283733,
  3602218, 3182878, 2740543, 4793971, 5269599, 2101410, 3704823, 1159875,
   394148,  928749, 1095468, 4874037, 2071829, 4361428, 3241972, 2156050,
  3415069, 1759347, 7562881, 4805951, 3756790, 6444618, 6663429, 4430364,
  5483103, 3192354,  556856, 3870317, 2917338, 1853806, 3345963, 1858416,
  3073009, 1277625, 5744944, 3852015, 4183372, 5157610, 5258977, 8106357,
  2508980, 2028118, 1937570, 4564692, 2811291, 5396636, 7270901, 4158088,
  1528066,  482649, 1148858, 5418153, 7814814,  169688, 2462444, 5046034,
  4213992, 4892034, 1987814, 5183169, 1736313,  235407, 5130263, 3258457,
  5801164, 1787943, 5989328, 6125690, 3482206, 4197502, 7080401, 6018354,
  7062739, 2461387, 3035980,  621164, 3901472, 7153756, 2925816, 3374250,
  1356448, 5604662, 2683270, 5601629, 4912752, 2312838, 7727142, 7921254,
   348812, 8052569, 1011223, 6026202, 4561790, 6458164, 6143691, 1744507,
     1753, 6444997, 5720892, 6924527, 2660408, 6600190, 8321269, 2772600,
  1182243,   87208,  636927, 4415111, 4423672, 6084020, 5095502, 4663471,
  8352605,  822541, 1009365, 5926272, 6400920, 1596822, 4423473, 4620952,
  6695264, 4969849, 2678278, 4611469, 4829411,  635956, 8129971, 5925040,
  4234153, 6607829, 2192938, 6653329, 2387513, 4768667, 8111961, 5199961,
  3747250, 2296099, 1239911, 4541938, 3195676, 2642980, 1254190, 8368000,
  2998219,  141835, 8291116, 2513018, 7025525,  613238, 7070156, 6161950,
  7921677, 6458423, 4040196, 4908348, 2039144, 6500539, 7561656, 6201452,
  6757063, 2105286, 6006015, 6346610,  586241, 7200804,  527981, 5637006,
  6903432, 1994046, 2491325, 6987258,  507927, 7192532, 7655613, 6545891,
  5346675, 8041997, 2647994, 3009748, 5767564, 4148469,  749577, 4357667,
  3980599, 2569011, 6764887, 1723229, 1665318, 2028038, 1163598, 5011144,
  3994671, 8368538, 7009900, 3020393, 3363542,  214880,  545376, 7609976,
  3105558, 7277073,  508145, 7826699,  860144, 3430436,  140244, 6866265,
  6195333, 3123762, 2358373, 6187330, 5365997, 6663603, 2926054, 7987710,
  8077412, 3531229, 4405932, 4606686, 1900052, 7598542, 1054478, 7648983,
};

/* FIPS 204 Algorithm 41: Forward NTT */

static inline void
fd_mldsa_ref_ntt( fd_mldsa_poly_t * p ) {
  ulong m = 0UL;
  for( ulong len=128UL; len>=1UL; len>>=1 ) {
    for( ulong start=0UL; start<256UL; start+=2UL*len ) {
      long zeta = (long)fd_mldsa_zetas[ ++m ];
      for( ulong j=start; j<start+len; j++ ) {
        long t = (zeta * (long)p->coeff[ j + len ]) % (long)FD_MLDSA_Q;
        p->coeff[ j + len ] = fd_mldsa_cmod_q( (long)p->coeff[ j ] - t );
        p->coeff[ j ]       = fd_mldsa_cmod_q( (long)p->coeff[ j ] + t );
      }
    }
  }
}

/* FIPS 204 Algorithm 42: Inverse NTT (outputs canonical in [0, q-1]). */

static inline void
fd_mldsa_ref_intt( fd_mldsa_poly_t * p ) {
  ulong m = 256UL;
  for( ulong len=1UL; len<=128UL; len<<=1 ) {
    for( ulong start=0UL; start<256UL; start+=2UL*len ) {
      long zeta = (long)(FD_MLDSA_Q - fd_mldsa_zetas[ --m ]);
      for( ulong j=start; j<start+len; j++ ) {
        long t = (long)p->coeff[ j ];
        p->coeff[ j ]       = fd_mldsa_cmod_q( t + (long)p->coeff[ j + len ] );
        p->coeff[ j + len ] = fd_mldsa_cmod_q( zeta * (t - (long)p->coeff[ j + len ]) );
      }
    }
  }
  /* 256^{-1} mod 8380417 = 8347681 */
  for( ulong j=0UL; j<256UL; j++ ) {
    p->coeff[ j ] = fd_mldsa_cmod_q( 8347681L * (long)p->coeff[ j ] );
  }
}

static inline void
fd_mldsa_ref_pointwise_mul( fd_mldsa_poly_t *       r,
                            fd_mldsa_poly_t const * a,
                            fd_mldsa_poly_t const * b ) {
  for( ulong i=0UL; i<256UL; i++ ) {
    r->coeff[ i ] = fd_mldsa_cmod_q( (long)a->coeff[ i ] * (long)b->coeff[ i ] );
  }
}

static inline void
fd_mldsa_ref_pointwise_acc_l4( fd_mldsa_poly_t *       r,
                               fd_mldsa_poly_t const   a[ FD_MLDSA44_L ],
                               fd_mldsa_poly_t const   b[ FD_MLDSA44_L ] ) {
  for( ulong i=0UL; i<256UL; i++ ) {
    long acc = 0L;
    for( ulong j=0UL; j<FD_MLDSA44_L; j++ ) {
      acc += (long)a[ j ].coeff[ i ] * (long)b[ j ].coeff[ i ];
    }
    r->coeff[ i ] = fd_mldsa_cmod_q( acc );
  }
}

static inline void
fd_mldsa_ref_poly_add( fd_mldsa_poly_t *       r,
                       fd_mldsa_poly_t const * a,
                       fd_mldsa_poly_t const * b ) {
  for( ulong i=0UL; i<256UL; i++ ) r->coeff[ i ] = a->coeff[ i ] + b->coeff[ i ];
}

static inline void
fd_mldsa_ref_poly_sub( fd_mldsa_poly_t *       r,
                       fd_mldsa_poly_t const * a,
                       fd_mldsa_poly_t const * b ) {
  for( ulong i=0UL; i<256UL; i++ ) r->coeff[ i ] = a->coeff[ i ] - b->coeff[ i ];
}

static inline void
fd_mldsa_ref_poly_cmod_q( fd_mldsa_poly_t * p ) {
  for( ulong i=0UL; i<256UL; i++ ) p->coeff[ i ] = fd_mldsa_cmod_q( (long)p->coeff[ i ] );
}

static inline void
fd_mldsa_ref_poly_center_q( fd_mldsa_poly_t * p ) {
  for( ulong i=0UL; i<256UL; i++ ) p->coeff[ i ] = fd_mldsa_center_q( p->coeff[ i ] );
}

static inline void
fd_mldsa_ref_poly_shiftl( fd_mldsa_poly_t * p ) {
  for( ulong i=0UL; i<256UL; i++ ) p->coeff[ i ] <<= FD_MLDSA_D;
}

/* FIPS 204 Algorithm 30: RejNTTPoly(rho || s || r) */

static inline void
fd_mldsa_ref_rej_ntt_poly( fd_mldsa_poly_t * r_out,
                           uchar const       rho[ 32 ],
                           uchar             col,
                           uchar             row ) {
  fd_shake_t sh;
  fd_shake128_init( &sh );
  uchar seed[ 34 ];
  fd_memcpy( seed, rho, 32UL );
  seed[ 32 ] = col;
  seed[ 33 ] = row;
  fd_shake_absorb( &sh, seed, 34UL );
  fd_shake_fini_shake( &sh );

  ulong ctr = 0UL;
  uchar buf[ FD_SHAKE128_RATE ];
  while( ctr < 256UL ) {
    fd_shake_squeeze( &sh, buf, FD_SHAKE128_RATE );
    for( ulong off=0UL; off<FD_SHAKE128_RATE && ctr<256UL; off+=3UL ) {
      uint val =  (uint)buf[ off       ]
               | ((uint)buf[ off + 1UL ] <<  8)
               | (((uint)buf[ off + 2UL ] & 0x7FU) << 16);
      if( val < (uint)FD_MLDSA_Q ) r_out->coeff[ ctr++ ] = (int)val;
    }
  }
}

/* FIPS 204 Algorithm 31: RejBoundedPoly(rho' || nonce) for eta = 2 */

static inline void FD_FN_SENSITIVE
fd_mldsa_ref_rej_bounded_poly( fd_mldsa_poly_t * r_out,
                               uchar const       rho_prime[ 64 ],
                               ushort            nonce ) {
  fd_shake_t sh;
  fd_shake256_init( &sh );
  uchar seed[ 66 ];
  fd_memcpy( seed, rho_prime, 64UL );
  seed[ 64 ] = (uchar)(nonce & 0xFFU);
  seed[ 65 ] = (uchar)(nonce >> 8);
  fd_shake_absorb( &sh, seed, 66UL );
  fd_shake_fini_shake( &sh );

  ulong ctr = 0UL;
  uchar buf[ FD_SHAKE256_RATE ];
  while( ctr < 256UL ) {
    fd_shake_squeeze( &sh, buf, FD_SHAKE256_RATE );
    for( ulong off=0UL; off<FD_SHAKE256_RATE && ctr<256UL; off++ ) {
      uint z0 = (uint)(buf[ off ] & 0x0FU);
      uint z1 = (uint)(buf[ off ] >> 4);
      if( z0 < 15U ) {
        z0 = z0 - (205U * z0 >> 10) * 5U; /* z0 % 5 */
        r_out->coeff[ ctr++ ] = 2 - (int)z0;
      }
      if( z1 < 15U && ctr < 256UL ) {
        z1 = z1 - (205U * z1 >> 10) * 5U; /* z1 % 5 */
        r_out->coeff[ ctr++ ] = 2 - (int)z1;
      }
    }
  }
  fd_shake_zero( &sh );
  fd_memzero_explicit( seed, sizeof(seed) );
  fd_memzero_explicit( buf,  sizeof(buf)  );
}

/* FIPS 204 Algorithm 34 (single poly of ExpandMask):
   SHAKE256(rho'' || IntegerToBytes(nonce, 2), 576) -> BitUnpack(gamma1). */

static inline void FD_FN_SENSITIVE
fd_mldsa_ref_expand_mask_poly( fd_mldsa_poly_t * r_out,
                               uchar const       rho_pp[ 64 ],
                               ushort            nonce ) {
  fd_shake_t sh;
  fd_shake256_init( &sh );
  uchar seed[ 66 ];
  fd_memcpy( seed, rho_pp, 64UL );
  seed[ 64 ] = (uchar)(nonce & 0xFFU);
  seed[ 65 ] = (uchar)(nonce >> 8);
  fd_shake_absorb( &sh, seed, 66UL );
  fd_shake_fini_shake( &sh );

  uchar buf[ FD_MLDSA44_POLYZ_PACKED_SZ ];
  fd_shake_squeeze( &sh, buf, sizeof(buf) );
  fd_mldsa_polyz_unpack( r_out, buf );

  fd_shake_zero( &sh );
  fd_memzero_explicit( seed, sizeof(seed) );
  fd_memzero_explicit( buf,  sizeof(buf)  );
}

/* FIPS 204 Algorithm 29: SampleInBall(c_tilde) for tau = 39. */

static inline void
fd_mldsa_ref_sample_in_ball( fd_mldsa_poly_t * c,
                             uchar const       c_tilde[ FD_MLDSA44_CTILDE_SZ ] ) {
  fd_shake_t sh;
  fd_shake256_init( &sh );
  fd_shake_absorb( &sh, c_tilde, FD_MLDSA44_CTILDE_SZ );
  fd_shake_fini_shake( &sh );

  uchar sign_bytes[ 8 ];
  fd_shake_squeeze( &sh, sign_bytes, 8UL );
  ulong signs = FD_LOAD( ulong, sign_bytes );

  fd_memset( c, 0, sizeof(*c) );
  for( ulong i=256UL - FD_MLDSA44_TAU; i<256UL; i++ ) {
    uchar j;
    do {
      fd_shake_squeeze( &sh, &j, 1UL );
    } while( (ulong)j > i );
    c->coeff[ i ] = c->coeff[ j ];
    c->coeff[ j ] = 1 - 2 * (int)(signs & 1UL);
    signs >>= 1;
  }
}

#endif /* HEADER_fd_src_ballet_mldsa_ref_fd_mldsa_ref_c */

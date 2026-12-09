#include <stdint.h>
#include "../fd_mlkem_private.h"
#include "../fd_mlkem_tables.h"
#include "../../../third_party/s2n-bignum/include/s2n-bignum.h"

static inline void
fd_mlkem_ntt( fd_mlkem_poly_t * p ) {
  mlkem_ntt_x86( p->coeff, fd_mlkem_qdata );
}

static inline void
fd_mlkem_intt( fd_mlkem_poly_t * p ) {
  mlkem_intt_x86( p->coeff, fd_mlkem_qdata );
}

static inline void
fd_mlkem_mulcache_compute( fd_mlkem_mulcache_t *   cache,
                           fd_mlkem_poly_t const * p ) {
  mlkem_mulcache_compute_x86( cache->coeff, p->coeff, fd_mlkem_qdata );
}

static inline void
fd_mlkem_basemul_k3( fd_mlkem_poly_t *         r,
                     fd_mlkem_poly_t const     a[ 3 ],
                     fd_mlkem_poly_t const     b[ 3 ],
                     fd_mlkem_mulcache_t const b_cache[ 3 ] ) {
  mlkem_basemul_k3( r->coeff, (short const *)a, (short const *)b, (short const *)b_cache );
}

static inline void
fd_mlkem_tomont( fd_mlkem_poly_t * p ) {
  mlkem_tomont( p->coeff );
}

static inline void
fd_mlkem_reduce( fd_mlkem_poly_t * p ) {
  mlkem_reduce( p->coeff );
}

static inline void
fd_mlkem_tobytes( uchar                   out[ 384 ],
                  fd_mlkem_poly_t const * p ) {
  mlkem_tobytes( out, p->coeff );
}

static inline void
fd_mlkem_frombytes( fd_mlkem_poly_t * r,
                    uchar const       in[ 384 ] ) {
  mlkem_frombytes( r->coeff, in );
}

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

#if defined(__BMI2__)
  uchar buf[ 3UL * FD_MLKEM_SHAKE128_RATE ];
  fd_keccak256_core( state );
  fd_memcpy( buf,                                sb, FD_MLKEM_SHAKE128_RATE );
  fd_keccak256_core( state );
  fd_memcpy( buf +     FD_MLKEM_SHAKE128_RATE,   sb, FD_MLKEM_SHAKE128_RATE );
  fd_keccak256_core( state );
  fd_memcpy( buf + 2UL*FD_MLKEM_SHAKE128_RATE,   sb, FD_MLKEM_SHAKE128_RATE );

  ulong ctr = mlkem_rej_uniform_VARIABLE_TIME( r->coeff, buf, sizeof(buf), fd_mlkem_rej_uniform_table );
  while( FD_UNLIKELY( ctr < 256UL ) ) {
    fd_mlkem_poly_t tmp;
    fd_keccak256_core( state );
    ulong n    = mlkem_rej_uniform_VARIABLE_TIME( tmp.coeff, sb, FD_MLKEM_SHAKE128_RATE, fd_mlkem_rej_uniform_table );
    ulong take = fd_ulong_min( 256UL - ctr, n );
    for( ulong k=0UL; k<take; k++ ) r->coeff[ ctr + k ] = tmp.coeff[ k ];
    ctr += take;
  }
#else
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
#endif

  mlkem_unpack( r->coeff );
}

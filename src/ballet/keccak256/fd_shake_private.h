#ifndef HEADER_fd_src_ballet_keccak256_fd_shake_private_h
#define HEADER_fd_src_ballet_keccak256_fd_shake_private_h

/* Portable FIPS 202 SHA-3 and SHAKE128/256 sponge helpers built on
   fd_keccak256_core (Keccak-f[1600]).  Shared across post-quantum
   ballet components (fd_mlkem, fd_mldsa, etc.). */

#include "fd_keccak256_private.h"

#define FD_SHA3_256_RATE (136UL)
#define FD_SHA3_512_RATE ( 72UL)
#define FD_SHAKE128_RATE (168UL)
#define FD_SHAKE256_RATE (136UL)

#define FD_SHA3_PAD_BYTE  ((uchar)0x06)
#define FD_SHAKE_PAD_BYTE ((uchar)0x1F)

struct fd_shake {
  ulong state[ 25 ];
  ulong pos;
  ulong rate;
};
typedef struct fd_shake fd_shake_t;

FD_PROTOTYPES_BEGIN

static inline void FD_FN_SENSITIVE
fd_shake_init( fd_shake_t * s,
               ulong        rate ) {
  fd_memset( s->state, 0, sizeof(s->state) );
  s->pos  = 0UL;
  s->rate = rate;
}

static inline void FD_FN_SENSITIVE
fd_shake_absorb( fd_shake_t *  s,
                 uchar const * in,
                 ulong         in_sz ) {
  uchar * sb   = (uchar *)s->state;
  ulong   pos  = s->pos;
  ulong   rate = s->rate;

  while( in_sz ) {
    ulong take = fd_ulong_min( in_sz, rate - pos );
    for( ulong i=0UL; i<take; i++ ) sb[ pos + i ] ^= in[ i ];
    pos   += take;
    in    += take;
    in_sz -= take;
    if( pos == rate ) {
      fd_keccak256_core( s->state );
      pos = 0UL;
    }
  }
  s->pos = pos;
}

static inline void FD_FN_SENSITIVE
fd_shake_fini( fd_shake_t * s,
               uchar        pad_byte ) {
  uchar * sb = (uchar *)s->state;
  sb[ s->pos       ] ^= pad_byte;
  sb[ s->rate - 1UL ] ^= (uchar)0x80;
  fd_keccak256_core( s->state );
  s->pos = 0UL;
}

static inline void FD_FN_SENSITIVE
fd_shake_squeeze( fd_shake_t * s,
                  uchar *      out,
                  ulong        out_sz ) {
  uchar const * sb   = (uchar const *)s->state;
  ulong         pos  = s->pos;
  ulong         rate = s->rate;

  while( out_sz ) {
    if( pos == rate ) {
      fd_keccak256_core( s->state );
      pos = 0UL;
    }
    ulong take = fd_ulong_min( out_sz, rate - pos );
    fd_memcpy( out, sb + pos, take );
    out    += take;
    out_sz -= take;
    pos    += take;
  }
  s->pos = pos;
}

static inline void FD_FN_SENSITIVE
fd_shake_zero( fd_shake_t * s ) {
  fd_memzero_explicit( s, sizeof(*s) );
}

static inline void FD_FN_SENSITIVE
fd_shake128_init( fd_shake_t * s ) { fd_shake_init( s, FD_SHAKE128_RATE ); }

static inline void FD_FN_SENSITIVE
fd_shake256_init( fd_shake_t * s ) { fd_shake_init( s, FD_SHAKE256_RATE ); }

static inline void FD_FN_SENSITIVE
fd_shake_fini_shake( fd_shake_t * s ) { fd_shake_fini( s, FD_SHAKE_PAD_BYTE ); }

static inline void FD_FN_SENSITIVE
fd_shake256_oneshot( uchar *       out,
                     ulong         out_sz,
                     uchar const * in,
                     ulong         in_sz ) {
  fd_shake_t s;
  fd_shake256_init( &s );
  fd_shake_absorb( &s, in, in_sz );
  fd_shake_fini_shake( &s );
  fd_shake_squeeze( &s, out, out_sz );
  fd_shake_zero( &s );
}

FD_PROTOTYPES_END

#endif /* HEADER_fd_src_ballet_keccak256_fd_shake_private_h */

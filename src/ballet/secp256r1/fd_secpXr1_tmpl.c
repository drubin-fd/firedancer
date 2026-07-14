/* fd_secpXr1_tmpl.c — ECDSA signature verification template.

   This file is included by fd_secp256r1.c and fd_secp384r1.c after
   defining curve-specific macros.  Do NOT compile this file directly.

   Required macros (see fd_secp256r1.c for an example instantiation):
   SECPXR1_VERIFY, SECPXR1_VERIFY_NO_LOW_S — function names
   SECPXR1_SCALAR_SZ — 32 or 48
   SECPXR1_SCALAR_T, SECPXR1_POINT_T — curve types
   SECPXR1_SHA_T, SECPXR1_SHA_HASH_SZ — hash type and output size
   SECPXR1_SHA_INIT, SECPXR1_SHA_APPEND, SECPXR1_SHA_FINI
   SECPXR1_scalar_frombytes, _frombytes_positive, _is_zero
   SECPXR1_scalar_from_digest, _mul, _inv
   SECPXR1_point_frombytes, _eq_x
   SECPXR1_double_scalar_mul_base
   SECPXR1_SUCCESS, SECPXR1_FAILURE */

int
SECPXR1_VERIFY( uchar const   msg[], /* msg_sz */
                ulong         msg_sz,
                uchar const   sig[ 2*SECPXR1_SCALAR_SZ ],
                uchar const   public_key[ 1+SECPXR1_SCALAR_SZ ],
                SECPXR1_SHA_T * sha ) {
  SECPXR1_SCALAR_T r[1], s[1], u1[1], u2[1];
  SECPXR1_POINT_T pub[1], Rcmp[1];

  /* Deserialize signature.
     Enforce 0 < r < n, 0 < s <= (n-1)/2.
     The condition on s avoids signature malleability. */
  if( FD_UNLIKELY( !SECPXR1_scalar_frombytes( r, sig ) ) )
    return SECPXR1_FAILURE;
  if( FD_UNLIKELY( !SECPXR1_scalar_frombytes_positive( s, sig+SECPXR1_SCALAR_SZ ) ) )
    return SECPXR1_FAILURE;
  if( FD_UNLIKELY( SECPXR1_scalar_is_zero( r ) || SECPXR1_scalar_is_zero( s ) ) )
    return SECPXR1_FAILURE;

  /* Deserialize public key. */
  if( FD_UNLIKELY( !SECPXR1_point_frombytes( pub, public_key ) ) )
    return SECPXR1_FAILURE;

  /* Hash message. */
  uchar hash[ SECPXR1_SHA_HASH_SZ ];
  SECPXR1_SHA_FINI( SECPXR1_SHA_APPEND( SECPXR1_SHA_INIT( sha ), msg, msg_sz ), hash );
  SECPXR1_scalar_from_digest( u1, hash );

  /* ECDSA sig verify. */
  SECPXR1_scalar_inv( s, s );
  SECPXR1_scalar_mul( u1, u1, s );
  SECPXR1_scalar_mul( u2, r, s );
  SECPXR1_double_scalar_mul_base( Rcmp, u1, pub, u2 );
  if( FD_LIKELY( SECPXR1_point_eq_x( Rcmp, r ) ) )
    return SECPXR1_SUCCESS;

  return SECPXR1_FAILURE;
}

int
SECPXR1_VERIFY_NO_LOW_S( uchar const   msg[], /* msg_sz */
                         ulong         msg_sz,
                         uchar const   sig[ 2*SECPXR1_SCALAR_SZ ],
                         uchar const   public_key[ 1+SECPXR1_SCALAR_SZ ],
                         SECPXR1_SHA_T * sha ) {
  SECPXR1_SCALAR_T r[1], s[1], u1[1], u2[1];
  SECPXR1_POINT_T pub[1], Rcmp[1];

  /* Deserialize signature.
     Unlike the low-S variant, accept any s in (0, n).
     This is correct for TLS/X.509 where signature malleability
     is not a concern. */
  if( FD_UNLIKELY( !SECPXR1_scalar_frombytes( r, sig ) ) )
    return SECPXR1_FAILURE;
  if( FD_UNLIKELY( !SECPXR1_scalar_frombytes( s, sig+SECPXR1_SCALAR_SZ ) ) )
    return SECPXR1_FAILURE;
  if( FD_UNLIKELY( SECPXR1_scalar_is_zero( r ) || SECPXR1_scalar_is_zero( s ) ) )
    return SECPXR1_FAILURE;

  /* Deserialize public key. */
  if( FD_UNLIKELY( !SECPXR1_point_frombytes( pub, public_key ) ) )
    return SECPXR1_FAILURE;

  /* Hash message. */
  uchar hash[ SECPXR1_SHA_HASH_SZ ];
  SECPXR1_SHA_FINI( SECPXR1_SHA_APPEND( SECPXR1_SHA_INIT( sha ), msg, msg_sz ), hash );
  SECPXR1_scalar_from_digest( u1, hash );

  /* ECDSA sig verify. */
  SECPXR1_scalar_inv( s, s );
  SECPXR1_scalar_mul( u1, u1, s );
  SECPXR1_scalar_mul( u2, r, s );
  SECPXR1_double_scalar_mul_base( Rcmp, u1, pub, u2 );
  if( FD_LIKELY( SECPXR1_point_eq_x( Rcmp, r ) ) )
    return SECPXR1_SUCCESS;

  return SECPXR1_FAILURE;
}

#ifndef HEADER_fd_src_ballet_mlkem_fd_mlkem_h
#define HEADER_fd_src_ballet_mlkem_fd_mlkem_h

/* fd_mlkem provides an API for ML-KEM-768 (FIPS 203), used by TLS 1.3
   post-quantum hybrid key exchange (RFC 10024 X25519MLKEM768).

   Callers supply explicit uniform random byte buffers (e.g. from
   fd_chacha_rng) and retain caller-managed buffers with zero heap
   allocation.

   For a TLS 1.3 client handshake:
     1. Generate 64 random bytes `seed` (d || z).
     2. Call `fd_mlkem768_keygen( ek, seed )` to produce the 1184-byte
        encapsulation key `ek` sent in ClientHello key_share.
     3. Upon receiving the 1088-byte ciphertext `ct` in ServerHello,
        call `fd_mlkem768_decaps( ss, ct, seed )` to recover the
        32-byte shared secret `ss` directly from `seed` (without
        retaining a 2400-byte decapsulation key in handshake state).

   For a TLS 1.3 server handshake:
     1. Generate 32 random bytes `rand` (m).
     2. Call `fd_mlkem768_encaps( ct, ss, peer_ek, rand )`, which
        performs the FIPS 203 Section 7.2 encapsulation key modulus
        check before producing `ct` and `ss`. */

#include "../fd_ballet_base.h"

/* Error codes */

#define FD_MLKEM_SUCCESS              ( 0)
#define FD_MLKEM_ERR_INVAL            (-1)

/* ML-KEM-768 sizes */

#define FD_MLKEM768_EK_SZ             (1184UL)
#define FD_MLKEM768_CT_SZ             (1088UL)
#define FD_MLKEM768_SHARED_SECRET_SZ  (  32UL)
#define FD_MLKEM768_SEED_SZ           (  64UL) /* 32-byte d || 32-byte z */
#define FD_MLKEM768_RAND_SZ           (  32UL) /* 32-byte encapsulation randomness m */

FD_PROTOTYPES_BEGIN

/* fd_mlkem768_keygen derives the 1184-byte ML-KEM-768 encapsulation key
   ek from the 64-byte FIPS 203 seed (d || z).  No alignment is required
   on any buffer. */

void FD_FN_SENSITIVE
fd_mlkem768_keygen( uchar       ek  [ FD_MLKEM768_EK_SZ ],
                    uchar const seed[ FD_MLKEM768_SEED_SZ ] );

/* fd_mlkem768_encaps implements FIPS 203 ML-KEM.Encaps_internal(ek, m)
   for ML-KEM-768, including the Section 7.2 encapsulation key modulus
   check.  rand must contain 32 uniformly random bytes.  On success,
   writes the 1088-byte ciphertext to ct, the 32-byte shared secret to
   ss, and returns FD_MLKEM_SUCCESS.  If ek fails validation, zeroes ss
   and returns FD_MLKEM_ERR_INVAL. */

int FD_FN_SENSITIVE
fd_mlkem768_encaps( uchar       ct  [ FD_MLKEM768_CT_SZ ],
                    uchar       ss  [ FD_MLKEM768_SHARED_SECRET_SZ ],
                    uchar const ek  [ FD_MLKEM768_EK_SZ ],
                    uchar const rand[ FD_MLKEM768_RAND_SZ ] );

/* fd_mlkem768_decaps implements FIPS 203 ML-KEM.Decaps_internal(dk, c)
   for ML-KEM-768 directly from the 64-byte seed (d || z), with
   constant-time implicit rejection on ciphertext mismatch.  Writes the
   32-byte shared secret to ss. */

void FD_FN_SENSITIVE
fd_mlkem768_decaps( uchar       ss  [ FD_MLKEM768_SHARED_SECRET_SZ ],
                    uchar const ct  [ FD_MLKEM768_CT_SZ ],
                    uchar const seed[ FD_MLKEM768_SEED_SZ ] );

FD_PROTOTYPES_END

#endif /* HEADER_fd_src_ballet_mlkem_fd_mlkem_h */

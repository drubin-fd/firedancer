#ifndef HEADER_fd_src_ballet_mldsa_fd_mldsa_h
#define HEADER_fd_src_ballet_mldsa_fd_mldsa_h

/* fd_mldsa provides an API for ML-DSA-44 (FIPS 204), a post-quantum
   lattice-based digital signature scheme (formerly CRYSTALS-Dilithium).

   Callers supply explicit uniform random byte buffers (e.g. from
   fd_chacha_rng) and retain caller-managed buffers with zero heap
   allocation.  No alignment is required on any buffer. */

#include "../fd_ballet_base.h"

/* Error codes */

#define FD_MLDSA_SUCCESS       ( 0)
#define FD_MLDSA_ERR_SIG       (-1)
#define FD_MLDSA_ERR_INVAL     (-2)

/* ML-DSA-44 sizes (FIPS 204 Table 1 & Table 2) */

#define FD_MLDSA44_SEED_SZ     (  32UL)
#define FD_MLDSA44_RND_SZ      (  32UL)
#define FD_MLDSA44_PK_SZ       (1312UL)
#define FD_MLDSA44_SK_SZ       (2560UL)
#define FD_MLDSA44_SIG_SZ      (2420UL)
#define FD_MLDSA44_CTX_MAX_SZ  ( 255UL)

FD_PROTOTYPES_BEGIN

/* fd_mldsa44_keygen implements FIPS 204 Algorithm 6
   (ML-DSA.KeyGen_internal): derives the 1312-byte public key pk and
   2560-byte secret key sk from the 32-byte seed xi. */

void FD_FN_SENSITIVE
fd_mldsa44_keygen( uchar       pk  [ FD_MLDSA44_PK_SZ ],
                   uchar       sk  [ FD_MLDSA44_SK_SZ ],
                   uchar const seed[ FD_MLDSA44_SEED_SZ ] );

/* fd_mldsa44_sign implements FIPS 204 Algorithm 2 (pure ML-DSA.Sign):
   computes a 2420-byte signature sig on msg (of length msg_sz, msg may
   be NULL if msg_sz==0) with optional context string ctx (of length
   ctx_sz <= FD_MLDSA44_CTX_MAX_SZ, ctx may be NULL if ctx_sz==0) under
   secret key sk and 32-byte randomness rnd (pass 32 zero bytes or NULL
   for deterministic signing).  Returns FD_MLDSA_SUCCESS on success, or
   FD_MLDSA_ERR_INVAL if ctx_sz > FD_MLDSA44_CTX_MAX_SZ. */

int FD_FN_SENSITIVE
fd_mldsa44_sign( uchar         sig[ FD_MLDSA44_SIG_SZ ],
                 uchar const * msg,
                 ulong         msg_sz,
                 uchar const * ctx,
                 ulong         ctx_sz,
                 uchar const   sk [ FD_MLDSA44_SK_SZ ],
                 uchar const   rnd[ FD_MLDSA44_RND_SZ ] );

/* fd_mldsa44_verify implements FIPS 204 Algorithm 3 (pure
   ML-DSA.Verify): verifies signature sig on msg with optional context
   ctx (ctx_sz <= FD_MLDSA44_CTX_MAX_SZ) under public key pk.  Returns
   FD_MLDSA_SUCCESS if valid, FD_MLDSA_ERR_INVAL if ctx_sz >
   FD_MLDSA44_CTX_MAX_SZ, or FD_MLDSA_ERR_SIG if verification fails. */

int
fd_mldsa44_verify( uchar const   sig[ FD_MLDSA44_SIG_SZ ],
                   uchar const * msg,
                   ulong         msg_sz,
                   uchar const * ctx,
                   ulong         ctx_sz,
                   uchar const   pk [ FD_MLDSA44_PK_SZ ] );

/* fd_mldsa44_sign_internal implements FIPS 204 Algorithm 7
   (ML-DSA.Sign_internal): signs a raw formatted message M' directly
   without prepending the pure ML-DSA domain-separation header.  rnd may
   be NULL or 32 zero bytes for deterministic signing. */

void FD_FN_SENSITIVE
fd_mldsa44_sign_internal( uchar         sig[ FD_MLDSA44_SIG_SZ ],
                          uchar const * msg,
                          ulong         msg_sz,
                          uchar const   sk [ FD_MLDSA44_SK_SZ ],
                          uchar const   rnd[ FD_MLDSA44_RND_SZ ] );

/* fd_mldsa44_verify_internal implements FIPS 204 Algorithm 8
   (ML-DSA.Verify_internal): verifies sig against raw formatted message
   M' under public key pk.  Returns FD_MLDSA_SUCCESS if valid, or
   FD_MLDSA_ERR_SIG otherwise. */

int
fd_mldsa44_verify_internal( uchar const   sig[ FD_MLDSA44_SIG_SZ ],
                            uchar const * msg,
                            ulong         msg_sz,
                            uchar const   pk [ FD_MLDSA44_PK_SZ ] );

FD_PROTOTYPES_END

#endif /* HEADER_fd_src_ballet_mldsa_fd_mldsa_h */

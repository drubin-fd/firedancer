#include "fd_secp256r1_private.h"

#define SECPXR1_VERIFY                fd_secp256r1_verify
#define SECPXR1_VERIFY_NO_LOW_S       fd_secp256r1_verify_no_low_s
#define SECPXR1_SCALAR_SZ             32
#define SECPXR1_SCALAR_T              fd_secp256r1_scalar_t
#define SECPXR1_POINT_T               fd_secp256r1_point_t
#define SECPXR1_SHA_T                 fd_sha256_t
#define SECPXR1_SHA_HASH_SZ           FD_SHA256_HASH_SZ
#define SECPXR1_SHA_INIT              fd_sha256_init
#define SECPXR1_SHA_APPEND            fd_sha256_append
#define SECPXR1_SHA_FINI              fd_sha256_fini
#define SECPXR1_scalar_frombytes          fd_secp256r1_scalar_frombytes
#define SECPXR1_scalar_frombytes_positive fd_secp256r1_scalar_frombytes_positive
#define SECPXR1_scalar_is_zero            fd_secp256r1_scalar_is_zero
#define SECPXR1_scalar_from_digest        fd_secp256r1_scalar_from_digest
#define SECPXR1_scalar_mul                fd_secp256r1_scalar_mul
#define SECPXR1_scalar_inv                fd_secp256r1_scalar_inv
#define SECPXR1_point_frombytes           fd_secp256r1_point_frombytes
#define SECPXR1_point_eq_x                fd_secp256r1_point_eq_x
#define SECPXR1_double_scalar_mul_base    fd_secp256r1_double_scalar_mul_base
#define SECPXR1_SUCCESS                   FD_SECP256R1_SUCCESS
#define SECPXR1_FAILURE                   FD_SECP256R1_FAILURE

#include "fd_secpXr1_tmpl.c"

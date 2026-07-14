#include "fd_secp384r1_private.h"

#define SECPXR1_VERIFY                fd_secp384r1_verify
#define SECPXR1_VERIFY_NO_LOW_S       fd_secp384r1_verify_no_low_s
#define SECPXR1_SCALAR_SZ             48
#define SECPXR1_SCALAR_T              fd_secp384r1_scalar_t
#define SECPXR1_POINT_T               fd_secp384r1_point_t
#define SECPXR1_SHA_T                 fd_sha512_t
#define SECPXR1_SHA_HASH_SZ           FD_SHA384_HASH_SZ
#define SECPXR1_SHA_INIT              fd_sha384_init
#define SECPXR1_SHA_APPEND            fd_sha384_append
#define SECPXR1_SHA_FINI              fd_sha384_fini
#define SECPXR1_scalar_frombytes          fd_secp384r1_scalar_frombytes
#define SECPXR1_scalar_frombytes_positive fd_secp384r1_scalar_frombytes_positive
#define SECPXR1_scalar_is_zero            fd_secp384r1_scalar_is_zero
#define SECPXR1_scalar_from_digest        fd_secp384r1_scalar_from_digest
#define SECPXR1_scalar_mul                fd_secp384r1_scalar_mul
#define SECPXR1_scalar_inv                fd_secp384r1_scalar_inv
#define SECPXR1_point_frombytes           fd_secp384r1_point_frombytes
#define SECPXR1_point_eq_x                fd_secp384r1_point_eq_x
#define SECPXR1_double_scalar_mul_base    fd_secp384r1_double_scalar_mul_base
#define SECPXR1_SUCCESS                   FD_SECP384R1_SUCCESS
#define SECPXR1_FAILURE                   FD_SECP384R1_FAILURE

#include "../secp256r1/fd_secpXr1_tmpl.c"

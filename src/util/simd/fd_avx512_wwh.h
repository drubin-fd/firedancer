#ifndef HEADER_fd_src_util_simd_fd_avx512_h
#error "Do not include this directly; use fd_avx512.h"
#endif

/* Vector ushort API **************************************************/

/* A wwh_t is a vector where each 16-bit wide lane holds an unsigned
   16-bit integer (a "ushort").

   These mirror the other APIs as much as possible.  Macros are
   preferred over static inlines when it is possible to do it robustly
   to reduce the risk of the compiler mucking it up. */

#define wwh_t __m512i

/* Constructors */

/* Given the ushort values, return ... */

#define wwh_bcast(b0) _mm512_set1_epi16( (ushort)(b0) ) /* [ b0 b0 ... b0 ] */


/* Predefined constants */

#define wwh_zero()           _mm512_setzero_si512()  /* wwh(0, 0, ... 0) */
#define wwh_one()            _mm512_set1_epi16( 1 )  /* wwh(1, 1, ... 1) */

/* Memory operations */
/* Note: wwh_{ld,st} assume m is 64-byte aligned while wwh_{ldu,stu}
   allow m to have arbitrary alignment */

static inline wwh_t wwh_ld( ushort const * m ) { return _mm512_load_epi32( m ); }  /* wwh( m[0], m[1], ... m[31] ) */
static inline void  wwh_st( ushort * m, wwh_t x ) { _mm512_store_epi32( m, x ); }  /* does m[0] = x0, m[1] = x1, ... m[31] = x31 */

static inline wwh_t wwh_ldu( void const * m ) { return _mm512_loadu_epi32( m ); } /* wwh( m[0], m[1], ... m[31] ) */
static inline void  wwh_stu( void * m, wwh_t x ) { _mm512_storeu_epi32( m, x ); } /* does m[0] = x0, m[1] = x1, ... m[31] = x31 */

/* Arithmetic operations */

#define wwh_add(x,y)   _mm512_add_epi16  ( (x), (y) ) /* wwh( x0+y0,       x1+y1,       ... x31+y31       ) */
#define wwh_sub(x,y)   _mm512_sub_epi16  ( (x), (y) ) /* wwh( x0-y0,       x1-y1,       ... x31-y31       ) */
#define wwh_mullo(x,y) _mm512_mullo_epi16( (x), (y) ) /* wwh( x0*y0,       x1*y1,       ... x31*y31       ) */
#define wwh_mulhi(x,y) _mm512_mulhi_epu16( (x), (y) ) /* wwh( (x0*y0)>>16, (x1*y1)>>16, ... (x31*y31)>>16 ) */
#define wwh_mul(x,y)   wwh_mullo( (x), (y) )

/* Bit operations */

#define wwh_shl(a,imm)        _mm512_slli_epi16  ( (a), (imm) ) /* [ a0<<imm a1<<imm ... a31<<imm ] */
#define wwh_shr(a,imm)        _mm512_srli_epi16  ( (a), (imm) ) /* [ a0>>imm a1>>imm ... a31>>imm ] */
#define wwh_shl_vector(a,b)   _mm512_sllv_epi16  ( (a), (b) )
#define wwh_shr_vector(a,b)   _mm512_srlv_epi16  ( (a), (b) )
#define wwh_and(a,b)          _mm512_and_si512   ( (a), (b) )
#define wwh_andnot(a,b)       _mm512_andnot_si512( (a), (b) )
#define wwh_or(a,b)           _mm512_or_si512    ( (a), (b) )
#define wwh_xor(a,b)          _mm512_xor_si512   ( (a), (b) )

/* Comparison & conditional operations */

#define wwh_eq(x,y)         ((uint)_mm512_cmpeq_epu16_mask     ( (x), (y) ))
#define wwh_ne(x,y)         ((uint)_mm512_cmpneq_epu16_mask    ( (x), (y) ))
#define wwh_gt(x,y)         ((uint)_mm512_cmpgt_epu16_mask     ( (x), (y) ))
#define wwh_lt(x,y)         ((uint)_mm512_cmplt_epu16_mask     ( (x), (y) ))
#define wwh_ge(x,y)         ((uint)_mm512_cmpge_epu16_mask     ( (x), (y) ))
#define wwh_le(x,y)         ((uint)_mm512_cmple_epu16_mask     ( (x), (y) ))
#define wwh_lt_if(c,x,y)    ((uint)_mm512_mask_cmplt_epu16_mask( (__mmask32)(c), (x), (y) ))

#define wwh_shr_if(c,x,n,z) _mm512_mask_srli_epi16( (z), (__mmask32)(c), (x), (n) )
#if defined(__AVX512VBMI2__)
#define wwh_compress(c,x)   _mm512_maskz_compress_epi16( (__mmask32)(c), (x) )
#endif

/* Width conversions */

#define wwh_to_wwi_lo(x) _mm512_cvtepu16_epi32( _mm512_castsi512_si256( (x) ) )
#define wwh_to_wwi_hi(x) _mm512_cvtepu16_epi32( _mm512_extracti64x4_epi64( (x), 1 ) )

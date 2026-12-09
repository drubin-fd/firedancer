#ifndef HEADER_fd_src_util_simd_fd_avx512_h
#error "Do not include this directly; use fd_avx512.h"
#endif

/* Vector short API ***************************************************/

/* A wws_t is a vector where each 16-bit wide lane holds a signed twos
   complement 16-bit integer (a "short").

   These mirror the other APIs as much as possible.  Macros are
   preferred over static inlines when it is possible to do it robustly
   to reduce the risk of the compiler mucking it up. */

#define wws_t __m512i

/* Constructors */

#define wws_bcast(h0) _mm512_set1_epi16( (short)(h0) ) /* [ h0 h0 ... h0 ] */

/* Predefined constants */

#define wws_zero() _mm512_setzero_si512() /* wws(0, 0, ... 0) */
#define wws_one()  _mm512_set1_epi16( 1 ) /* wws(1, 1, ... 1) */

/* Memory operations */
/* Note: wws_{ld,st} assume m is 64-byte aligned while wws_{ldu,stu}
   allow m to have arbitrary alignment */

static inline wws_t wws_ld ( short const * m )          { return _mm512_load_si512 ( (__m512i const *)m ); }
static inline void  wws_st ( short *       m, wws_t x ) {        _mm512_store_si512( (__m512i *      )m, x ); }

static inline wws_t wws_ldu( void const *  m )          { return _mm512_loadu_si512 ( (__m512i const *)m ); }
static inline void  wws_stu( void *        m, wws_t x ) {        _mm512_storeu_si512( (__m512i *      )m, x ); }

/* Arithmetic operations */

#define wws_neg(x)    _mm512_sub_epi16   ( _mm512_setzero_si512(), (x) ) /* [ -x0          -x1          ... -x31          ] */
#define wws_abs(x)    _mm512_abs_epi16   ( (x) )                         /* [ |x0|         |x1|         ... |x31|         ] */
#define wws_min(x,y)  _mm512_min_epi16   ( (x), (y) )                    /* [ min(x0,y0)   min(x1,y1)   ... min(x31,y31)  ] */
#define wws_max(x,y)  _mm512_max_epi16   ( (x), (y) )                    /* [ max(x0,y0)   max(x1,y1)   ... max(x31,y31)  ] */
#define wws_add(x,y)  _mm512_add_epi16   ( (x), (y) )                    /* [ x0+y0        x1+y1        ... x31+y31       ] */
#define wws_sub(x,y)  _mm512_sub_epi16   ( (x), (y) )                    /* [ x0-y0        x1-y1        ... x31-y31       ] */
#define wws_mullo(x,y) _mm512_mullo_epi16( (x), (y) )                    /* [ (x0*y0)      (x1*y1)      ... (x31*y31)     ] */
#define wws_mulhi(x,y) _mm512_mulhi_epi16( (x), (y) )                    /* [ (x0*y0)>>16  (x1*y1)>>16  ... (x31*y31)>>16 ] */
#define wws_mulhrs(x,y) _mm512_mulhrs_epi16( (x), (y) )                  /* [ (x0*y0+2^14)>>15          ...               ] */
#define wws_mul(x,y)  wws_mullo( (x), (y) )

/* wws_madd_wwi multiplies adjacent signed 16-bit pairs and sums into
   16 signed 32-bit lanes: [ x0*y0+x1*y1, x2*y2+x3*y3, ... ].
   wws_madd_acc_wwi adds that into acc (using AVX-512VNNI vpdpwssd when
   available). */

#define wws_madd_wwi(x,y) _mm512_madd_epi16( (x), (y) )
#if defined(__AVX512VNNI__)
#define wws_madd_acc_wwi(acc,x,y) _mm512_dpwssd_epi32( (acc), (x), (y) )
#else
#define wws_madd_acc_wwi(acc,x,y) _mm512_add_epi32( (acc), _mm512_madd_epi16( (x), (y) ) )
#endif

/* Bit operations */

#define wws_not(a)           _mm512_xor_si512  ( _mm512_set1_epi16( -1 ), (a) )
#define wws_shl(a,imm)       _mm512_slli_epi16 ( (a), (imm) ) /* [ a0<<imm a1<<imm ... a31<<imm ] */
#define wws_shr(a,imm)       _mm512_srai_epi16 ( (a), (imm) ) /* [ a0>>imm a1>>imm ... a31>>imm ] (signed) */
#define wws_shru(a,imm)      _mm512_srli_epi16 ( (a), (imm) ) /* [ a0>>imm a1>>imm ... a31>>imm ] (unsigned) */
#define wws_shl_vector(a,b)  _mm512_sllv_epi16 ( (a), (b) )
#define wws_shr_vector(a,b)  _mm512_srav_epi16 ( (a), (b) )
#define wws_shru_vector(a,b) _mm512_srlv_epi16 ( (a), (b) )
#define wws_and(a,b)         _mm512_and_si512  ( (a), (b) )
#define wws_andnot(a,b)      _mm512_andnot_si512( (a), (b) )
#define wws_or(a,b)          _mm512_or_si512   ( (a), (b) )
#define wws_xor(a,b)         _mm512_xor_si512  ( (a), (b) )

/* Comparison & mask operations */

#define wws_eq(x,y)      ((uint)_mm512_cmpeq_epi16_mask ( (x), (y) ))
#define wws_ne(x,y)      ((uint)_mm512_cmpneq_epi16_mask( (x), (y) ))
#define wws_gt(x,y)      ((uint)_mm512_cmpgt_epi16_mask ( (x), (y) ))
#define wws_lt(x,y)      ((uint)_mm512_cmplt_epi16_mask ( (x), (y) ))
#define wws_ge(x,y)      ((uint)_mm512_cmpge_epi16_mask ( (x), (y) ))
#define wws_le(x,y)      ((uint)_mm512_cmple_epi16_mask ( (x), (y) ))
#define wws_signmask(x)  ((uint)_mm512_movepi16_mask    ( (x) )) /* bit i = (x[i] < 0) */

/* Conditional operations */

#define wws_if(c,x,y)        _mm512_mask_blend_epi16( (__mmask32)(c), (y), (x) )
#define wws_add_if(c,x,y,z)  _mm512_mask_add_epi16  ( (z), (__mmask32)(c), (x), (y) )
#define wws_sub_if(c,x,y,z)  _mm512_mask_sub_epi16  ( (z), (__mmask32)(c), (x), (y) )
#define wws_shru_if(c,x,n,z) _mm512_mask_srli_epi16 ( (z), (__mmask32)(c), (x), (n) )
#define wws_notczero(c,x)    _mm512_maskz_mov_epi16 ( (__mmask32)(c), (x) ) /* [ c0?x0:0 ... ] */

/* Width conversions */

#define wws_from_wb(x)      _mm512_cvtepi8_epi16( (x) )
#define wws_pack_ws(lo,hi)  _mm512_inserti64x4( _mm512_castsi256_si512( (lo) ), (hi), 1 )

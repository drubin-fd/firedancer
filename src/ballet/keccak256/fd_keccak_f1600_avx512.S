/* Zero-spill 32-register AVX-512 Keccak-f[1600] permutations:
     - fd_keccak_f1600_x8( __m512i state[ 25 ] )   (8-way ZMM)
     - fd_keccak_f1600_x4( __m256i state[ 25 ] )   (4-way YMM, AVX-512VL)
     - fd_keccak_f1600_x2( __m128i state[ 25 ] )   (2-way XMM, AVX-512VL)
     - fd_keccak_f1600_x1( ulong   state[ 25 ] )   (1-way XMM, AVX-512VL)

   All 25 state lanes reside in registers 0..24 across all 24 rounds.
   Registers 25..31 hold Theta parities D[0..4] (5 regs) and two Chi
   temporaries (2 regs) for exact 32-register allocation with zero stack
   spills.  Four consecutive rounds form an in-place diagonal cycle
   (order 4 under Pi), keeping total code size compact in L1I cache. */

.section .rodata
.p2align 6
.Lkeccak_rc:
  .quad 0x0000000000000001, 0x0000000000008082
  .quad 0x800000000000808a, 0x8000000080008000
  .quad 0x000000000000808b, 0x0000000080000001
  .quad 0x8000000080008081, 0x8000000000008009
  .quad 0x000000000000008a, 0x0000000000000088
  .quad 0x0000000080008009, 0x000000008000000a
  .quad 0x000000008000808b, 0x800000000000008b
  .quad 0x8000000000008089, 0x8000000000008003
  .quad 0x8000000000008002, 0x8000000000000080
  .quad 0x000000000000800a, 0x800000008000000a
  .quad 0x8000000080008081, 0x8000000000008080
  .quad 0x0000000080000001, 0x8000000080008008

.text

/* Compute Theta D[0..4] in registers:
   D0 = reg30, D1 = reg26, D2 = reg28, D3 = reg31, D4 = reg29.
   Free temporaries after Theta: T0 = reg25, T1 = reg27. */

.macro KECCAK_THETA r
  vmovdqa64  %\r\()0,  %\r\()25
  vmovdqa64  %\r\()1,  %\r\()26
  vmovdqa64  %\r\()2,  %\r\()27
  vmovdqa64  %\r\()3,  %\r\()28
  vmovdqa64  %\r\()4,  %\r\()29
  vpternlogq $0x96, %\r\()10, %\r\()5,  %\r\()25
  vpternlogq $0x96, %\r\()11, %\r\()6,  %\r\()26
  vpternlogq $0x96, %\r\()12, %\r\()7,  %\r\()27
  vpternlogq $0x96, %\r\()13, %\r\()8,  %\r\()28
  vpternlogq $0x96, %\r\()14, %\r\()9,  %\r\()29
  vpternlogq $0x96, %\r\()20, %\r\()15, %\r\()25
  vpternlogq $0x96, %\r\()21, %\r\()16, %\r\()26
  vpternlogq $0x96, %\r\()22, %\r\()17, %\r\()27
  vpternlogq $0x96, %\r\()23, %\r\()18, %\r\()28
  vpternlogq $0x96, %\r\()24, %\r\()19, %\r\()29

  vprolq     $1, %\r\()26, %\r\()30
  vpxorq     %\r\()29, %\r\()30, %\r\()30        /* D0 = r30 */
  vprolq     $1, %\r\()29, %\r\()31
  vpxorq     %\r\()27, %\r\()31, %\r\()31        /* D3 = r31 */
  vprolq     $1, %\r\()25, %\r\()29
  vpxorq     %\r\()28, %\r\()29, %\r\()29        /* D4 = r29 */
  vprolq     $1, %\r\()28, %\r\()28
  vpxorq     %\r\()26, %\r\()28, %\r\()28        /* D2 = r28 */
  vprolq     $1, %\r\()27, %\r\()26
  vpxorq     %\r\()25, %\r\()26, %\r\()26        /* D1 = r26 */
.endm

/* In-place Theta-apply + Rho + Chi on one 5-lane diagonal (l0..l4).
   For sh != 0, fuses the 5-cycle Pi shift directly into the 3-operand
   vpxorq + vprolq chain (zero extra permutation moves!):
     - sh=0: B[0..4] land directly in (l0, l1, l2, l3, l4)
     - sh!=0: B[0] lands in T0=r25 and B[1..4] land directly in (l1..l4)
   Then Chi computes all 5 outputs directly into (l0..l4) with only 2
   vmovdqa64 saves (the theoretical minimum). */

.macro KECCAK_DIAG r, l0, l1, l2, l3, l4, r0, r1, r2, r3, r4, sh
  vpxorq     %\r\()30, %\r\()\l0, %\r\()\l0
  vpxorq     %\r\()26, %\r\()\l1, %\r\()\l1
  vpxorq     %\r\()28, %\r\()\l2, %\r\()\l2
  vpxorq     %\r\()31, %\r\()\l3, %\r\()\l3
  vpxorq     %\r\()29, %\r\()\l4, %\r\()\l4
.if \sh == 0
.if \r0 != 0
  vprolq     $\r0, %\r\()\l0, %\r\()\l0
.endif
  vprolq     $\r1, %\r\()\l1, %\r\()\l1
  vprolq     $\r2, %\r\()\l2, %\r\()\l2
  vprolq     $\r3, %\r\()\l3, %\r\()\l3
  vprolq     $\r4, %\r\()\l4, %\r\()\l4
  vmovdqa64  %\r\()\l0, %\r\()25
  vmovdqa64  %\r\()\l1, %\r\()27
.else
.if \sh == 1
  /* k0=4, k1=3, k2=2, k3=1 */
  vprolq     $\r4, %\r\()\l4, %\r\()25
  vprolq     $\r3, %\r\()\l3, %\r\()\l4
  vprolq     $\r2, %\r\()\l2, %\r\()\l3
  vprolq     $\r1, %\r\()\l1, %\r\()\l2
  vprolq     $\r0, %\r\()\l0, %\r\()\l1
.elseif \sh == 2
  /* k0=3, k1=1, k2=4, k3=2 */
  vprolq     $\r3, %\r\()\l3, %\r\()25
  vprolq     $\r1, %\r\()\l1, %\r\()\l3
  vprolq     $\r4, %\r\()\l4, %\r\()\l1
  vprolq     $\r2, %\r\()\l2, %\r\()\l4
  vprolq     $\r0, %\r\()\l0, %\r\()\l2
.elseif \sh == 3
  /* k0=2, k1=4, k2=1, k3=3 */
  vprolq     $\r2, %\r\()\l2, %\r\()25
  vprolq     $\r4, %\r\()\l4, %\r\()\l2
  vprolq     $\r1, %\r\()\l1, %\r\()\l4
  vprolq     $\r3, %\r\()\l3, %\r\()\l1
  vprolq     $\r0, %\r\()\l0, %\r\()\l3
.elseif \sh == 4
  /* k0=1, k1=2, k2=3, k3=4 */
  vprolq     $\r1, %\r\()\l1, %\r\()25
  vprolq     $\r2, %\r\()\l2, %\r\()\l1
  vprolq     $\r3, %\r\()\l3, %\r\()\l2
  vprolq     $\r4, %\r\()\l4, %\r\()\l3
  vprolq     $\r0, %\r\()\l0, %\r\()\l4
.endif
  vmovdqa64  %\r\()25,  %\r\()\l0
  vmovdqa64  %\r\()\l1, %\r\()27
.endif
  vpternlogq $0xd2, %\r\()\l2, %\r\()\l1, %\r\()\l0
  vpternlogq $0xd2, %\r\()\l3, %\r\()\l2, %\r\()\l1
  vpternlogq $0xd2, %\r\()\l4, %\r\()\l3, %\r\()\l2
  vpternlogq $0xd2, %\r\()25,  %\r\()\l4, %\r\()\l3
  vpternlogq $0xd2, %\r\()27,  %\r\()25,  %\r\()\l4
.endm

.macro KECCAK_4ROUNDS r, bcast
  /* Round +0 */
  KECCAK_THETA \r
  KECCAK_DIAG  \r,  0,  6, 12, 18, 24,  0, 44, 43, 21, 14, 0
  vpxorq       0(%rsi)\bcast, %\r\()0, %\r\()0
  KECCAK_DIAG  \r, 10, 16, 22,  3,  9,  3, 45, 61, 28, 20, 2
  KECCAK_DIAG  \r, 20,  1,  7, 13, 19, 18,  1,  6, 25,  8, 4
  KECCAK_DIAG  \r,  5, 11, 17, 23,  4, 36, 10, 15, 56, 27, 1
  KECCAK_DIAG  \r, 15, 21,  2,  8, 14, 41,  2, 62, 55, 39, 3

  /* Round +1 */
  KECCAK_THETA \r
  KECCAK_DIAG  \r,  0, 16,  7, 23, 14,  0, 44, 43, 21, 14, 0
  vpxorq       8(%rsi)\bcast, %\r\()0, %\r\()0
  KECCAK_DIAG  \r, 20, 11,  2, 18,  9,  3, 45, 61, 28, 20, 2
  KECCAK_DIAG  \r, 15,  6, 22, 13,  4, 18,  1,  6, 25,  8, 4
  KECCAK_DIAG  \r, 10,  1, 17,  8, 24, 36, 10, 15, 56, 27, 1
  KECCAK_DIAG  \r,  5, 21, 12,  3, 19, 41,  2, 62, 55, 39, 3

  /* Round +2 */
  KECCAK_THETA \r
  KECCAK_DIAG  \r,  0, 11, 22,  8, 19,  0, 44, 43, 21, 14, 0
  vpxorq       16(%rsi)\bcast, %\r\()0, %\r\()0
  KECCAK_DIAG  \r, 15,  1, 12, 23,  9,  3, 45, 61, 28, 20, 2
  KECCAK_DIAG  \r,  5, 16,  2, 13, 24, 18,  1,  6, 25,  8, 4
  KECCAK_DIAG  \r, 20,  6, 17,  3, 14, 36, 10, 15, 56, 27, 1
  KECCAK_DIAG  \r, 10, 21,  7, 18,  4, 41,  2, 62, 55, 39, 3

  /* Round +3 */
  KECCAK_THETA \r
  KECCAK_DIAG  \r,  0,  1,  2,  3,  4,  0, 44, 43, 21, 14, 0
  vpxorq       24(%rsi)\bcast, %\r\()0, %\r\()0
  KECCAK_DIAG  \r,  5,  6,  7,  8,  9,  3, 45, 61, 28, 20, 2
  KECCAK_DIAG  \r, 10, 11, 12, 13, 14, 18,  1,  6, 25,  8, 4
  KECCAK_DIAG  \r, 15, 16, 17, 18, 19, 36, 10, 15, 56, 27, 1
  KECCAK_DIAG  \r, 20, 21, 22, 23, 24, 41,  2, 62, 55, 39, 3
.endm

.macro KECCAK_LOAD_ALL r, stride
.irp i, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24
  vmovdqu64 (\i * \stride)(%rdi), %\r\()\i
.endr
.endm

.macro KECCAK_STORE_ALL r, stride
.irp i, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24
  vmovdqu64 %\r\()\i, (\i * \stride)(%rdi)
.endr
.endm

/* void fd_keccak_f1600_x8( __m512i state[ 25 ] ) */
.globl fd_keccak_f1600_x8
.type  fd_keccak_f1600_x8, @function
.p2align 5
fd_keccak_f1600_x8:
  endbr64
  KECCAK_LOAD_ALL zmm, 64
  leaq .Lkeccak_rc(%rip), %rsi
  movl $6, %ecx
.p2align 4
.Lx8_loop:
  KECCAK_4ROUNDS zmm, {1to8}
  addq $32, %rsi
  decl %ecx
  jnz  .Lx8_loop
  KECCAK_STORE_ALL zmm, 64
  ret
.size fd_keccak_f1600_x8, .-fd_keccak_f1600_x8

/* void fd_keccak_f1600_x4( __m256i state[ 25 ] ) */
.globl fd_keccak_f1600_x4
.type  fd_keccak_f1600_x4, @function
.p2align 5
fd_keccak_f1600_x4:
  endbr64
  KECCAK_LOAD_ALL ymm, 32
  leaq .Lkeccak_rc(%rip), %rsi
  movl $6, %ecx
.p2align 4
.Lx4_loop:
  KECCAK_4ROUNDS ymm, {1to4}
  addq $32, %rsi
  decl %ecx
  jnz  .Lx4_loop
  KECCAK_STORE_ALL ymm, 32
  ret
.size fd_keccak_f1600_x4, .-fd_keccak_f1600_x4

/* void fd_keccak_f1600_x2( __m128i state[ 25 ] ) */
.globl fd_keccak_f1600_x2
.type  fd_keccak_f1600_x2, @function
.p2align 5
fd_keccak_f1600_x2:
  endbr64
  KECCAK_LOAD_ALL xmm, 16
  leaq .Lkeccak_rc(%rip), %rsi
  movl $6, %ecx
.p2align 4
.Lx2_loop:
  KECCAK_4ROUNDS xmm, {1to2}
  addq $32, %rsi
  decl %ecx
  jnz  .Lx2_loop
  KECCAK_STORE_ALL xmm, 16
  ret
.size fd_keccak_f1600_x2, .-fd_keccak_f1600_x2

/* void fd_keccak_f1600_x1( ulong state[ 25 ] ) */
.globl fd_keccak_f1600_x1
.type  fd_keccak_f1600_x1, @function
.p2align 5
fd_keccak_f1600_x1:
  endbr64
.irp i, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24
  vmovq (\i * 8)(%rdi), %xmm\i
.endr
  leaq .Lkeccak_rc(%rip), %rsi
  movl $6, %ecx
.p2align 4
.Lx1_loop:
  KECCAK_4ROUNDS xmm, {1to2}
  addq $32, %rsi
  decl %ecx
  jnz  .Lx1_loop
.irp i, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24
  vmovq %xmm\i, (\i * 8)(%rdi)
.endr
  ret
.size fd_keccak_f1600_x1, .-fd_keccak_f1600_x1

.section .note.GNU-stack,"",@progbits

.section ".note.gnu.property", "a"
.p2align 3
.long 1f - 0f
.long 4f - 1f
.long 5
0:
.byte 0x47, 0x4e, 0x55, 0
1:
.p2align 3
.long 0xc0000002
.long 3f - 2f
2:
.long 3
3:
.p2align 3
4:

$(call add-hdrs,fd_mlkem.h)

ifdef FD_HAS_AVX512
$(call add-objs,avx512/fd_mlkem,fd_ballet)
else
$(call add-objs,ref/fd_mlkem,fd_ballet)
endif

ifdef FD_HAS_S2NBIGNUM
$(call make-unit-test,test_mlkem,test_mlkem,fd_ballet s2n_bignum fd_util)
else
$(call make-unit-test,test_mlkem,test_mlkem,fd_ballet fd_util)
endif
$(call run-unit-test,test_mlkem)

$(call add-hdrs,fd_mldsa.h)

ifdef FD_HAS_AVX512
$(call add-objs,avx512/fd_mldsa,fd_ballet)
else
$(call add-objs,ref/fd_mldsa,fd_ballet)
endif

ifdef FD_HAS_S2NBIGNUM
$(call make-unit-test,test_mldsa,test_mldsa,fd_ballet s2n_bignum fd_util)
else
$(call make-unit-test,test_mldsa,test_mldsa,fd_ballet fd_util)
endif
$(call run-unit-test,test_mldsa)

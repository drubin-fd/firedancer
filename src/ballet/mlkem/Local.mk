$(call add-hdrs,fd_mlkem.h fd_mlkem_private.h fd_mlkem_tables.h)
$(call add-objs,fd_mlkem,fd_ballet)
ifdef FD_HAS_S2NBIGNUM
$(call make-unit-test,test_mlkem,test_mlkem,fd_ballet s2n_bignum fd_util)
else
$(call make-unit-test,test_mlkem,test_mlkem,fd_ballet fd_util)
endif
$(call run-unit-test,test_mlkem)

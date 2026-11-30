MAIN := Coverletter_jcss_initial_submission_uva
TEX := latexmk
MON_OPT := -pvc
CLN_OPT := -CA

.PHONY: all monitor clean

all: ${MAIN}.pdf

${MAIN}.pdf:
	${TEX} ${MAIN}.tex

monitor:
	${TEX} ${MON_OPT} ${MAIN}.tex

clean:
	${TEX} ${CLN_OPT} ${MAIN}.tex

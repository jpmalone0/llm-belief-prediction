MAIN := main
SUPP := supp
TEX := latexmk
MON_OPT := -pvc
CLN_OPT := -CA

.PHONY: all main-monitor supp-monitor wordcount clean diff

all: ${MAIN}.pdf ${SUPP}.pdf

${MAIN}.pdf:
	${TEX} ${MAIN}.tex

${SUPP}.pdf:
	${TEX} ${SUPP}.tex

main-monitor:
	${TEX} ${MON_OPT} ${MAIN}.tex

supp-monitor:
	${TEX} ${MON_OPT} ${SUPP}.tex

clean:
	${TEX} ${CLN_OPT} ${MAIN}.tex
	${TEX} ${CLN_OPT} ${SUPP}.tex

wordcount:
	detex -l -n -w ${MAIN}.tex | wc -w

# Tracked-changes PDF against the submitted manuscript (paper/01292026_jcso).
# The sed call restores \cmidrule(lr){a-b}, which latexdiff wraps in markup.
OLD := ../01292026_jcso/main.tex
diff:
	latexdiff --flatten --type=UNDERLINE $(OLD) ${MAIN}.tex \
	  | sed -E 's/\\cmidrule\\DIF(add|del)(FL)?\{(\([^)]*\))\}\{\\DIF(add|del)(FL)?\{([^}]*)\}\}/\\cmidrule\3{\6}/g' \
	  > ${MAIN}_diff.tex
	${TEX} -pdf -interaction=nonstopmode ${MAIN}_diff.tex


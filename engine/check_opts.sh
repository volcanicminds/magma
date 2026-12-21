#!/bin/sh
# Options are read in one place only: src/opts.c and its registry. A command line
# test outside it (a comparison with a "-..." literal, a look at argv's leading dash, getopt)
# would take an option the registry, the help and the settings file do not know. Run by make before
# every link; exits 1 and names the lines on a hit. Usage: check_opts.sh [src dir], default src.
dir=${1:-src}
[ -f "$dir/opts.c" ] || { echo "check_opts: no $dir/opts.c" >&2; exit 2; }
hits=$(grep -nE \
    -e '(str|strn|strcase|strncase|mem)cmp *\([^;]*"-' \
    -e "\b(argv|args?)(\[[^]]*\])*\[0\] *[!=]= *'-'" \
    -e "'-' *[!=]= *(argv|args?)(\[[^]]*\])*\[0\]" \
    -e '\bgetopt(_long)? *\(' \
    "$dir"/*.c "$dir"/*.m "$dir"/*.h 2>/dev/null | grep -v "^$dir/opts\.[ch]:")
if [ -n "$hits" ]; then
    echo "check_opts: options are read only in $dir/opts.c (magma_opts); move these there:" >&2
    echo "$hits" >&2
    exit 1
fi

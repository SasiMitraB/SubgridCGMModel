#!/usr/bin/env bash
# Checks that a run with <subgrid> (every model set to zero) gives the same outputs as
# plain Hydro, using the kh_radiative_cooling pgen and kh_fid3D_64_cool.athinput.
#
#   1. builds athenak with -DPROBLEM=kh_radiative_cooling (skip with --no-build)
#   2. runs plain Hydro twice (checks the white-noise seed is reproducible) and once
#      with <subgrid>
#   3. compares the history files byte for byte, and the .bin and .rst files after the
#      <par_end> marker (their headers hold a copy of the input file, which differs by
#      the <subgrid> block)
#
# Usage: ./compare_subgrid_and_hydro.sh [--no-build]
# Run directories hydro_run1, hydro_run2, subgrid_run must not exist already.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ATHENAK="$HERE/../athenak"
BUILD="$HERE/build"
EXE="$HERE/athena"
HYDRO_IN="$HERE/kh_fid3D_64_cool_hydro.athinput"
SUBGRID_IN="$HERE/kh_fid3D_64_cool_subgrid.athinput"

# (1) build
if [[ "${1:-}" != "--no-build" ]]; then
  cmake -S "$ATHENAK" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
        -DPROBLEM=kh_radiative_cooling
  cmake --build "$BUILD" -j "$(sysctl -n hw.ncpu 2>/dev/null || nproc)"
  cp "$BUILD/src/athena" "$EXE"
fi

# (2) runs
for d in hydro_run1 hydro_run2 subgrid_run; do
  if [[ -e "$HERE/$d" ]]; then
    echo "$HERE/$d already exists; move or delete it first" >&2
    exit 1
  fi
done
run() {  # run <dir> <input>
  mkdir "$HERE/$1"
  echo "running $1 ..."
  (cd "$HERE/$1" && "$EXE" -i "$2" > log 2>&1)
  grep "cycle=" "$HERE/$1/log" | tail -1
}
run hydro_run1 "$HYDRO_IN"
run hydro_run2 "$HYDRO_IN"
run subgrid_run "$SUBGRID_IN"

# (3) compare
python3 -I - "$HERE" <<'EOF'
import glob, os, sys

here = sys.argv[1]

def data(path):
    d = open(path, 'rb').read()
    if path.endswith(('.bin', '.rst')):
        k = d.find(b'<par_end>')
        assert k >= 0, path
        d = d[k:]
    return d

def compare(a, b):
    files = sorted(os.path.relpath(p, a)
                   for p in glob.glob(os.path.join(a, '**', '*'), recursive=True)
                   if os.path.isfile(p) and os.path.basename(p) != 'log')
    bad = [f for f in files
           if not os.path.isfile(os.path.join(b, f))
           or data(os.path.join(a, f)) != data(os.path.join(b, f))]
    for f in bad:
        print('  DIFF', f)
    print(f'  {len(files) - len(bad)}/{len(files)} files identical')
    return not bad

ok = True
for a, b in [('hydro_run1', 'hydro_run2'), ('hydro_run1', 'subgrid_run')]:
    print(f'{a} vs {b}:')
    ok &= compare(os.path.join(here, a), os.path.join(here, b))
print('PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
EOF

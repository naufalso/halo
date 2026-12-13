# Shared helper for the open-model eval scripts: thin the prepared benchmark lists of a run.
# thin_parts <run_dir> smoke <N>   -> about N items per part (first ceil(N / benchmarks) items of each benchmark)
# thin_parts <run_dir> every <K>   -> every K-th item of each benchmark (stratified subset; K=5 keeps 20%)
# thin_parts <run_dir> retry <ids_file> -> only items whose line contains one of the fixed strings in ids_file (benchmarks without a hit are dropped)
# The full lists stay as <part>_benchmarks.txt.full; the thinned files sit next to the originals.
thin_parts() {
    local run=$1 mode=$2 n=$3 part list nb k f d out arr
    for part in t1 cti general test19 final; do
        list="$run/inputs/${part}_benchmarks.txt"
        [ -f "$list" ] || continue
        cp -n "$list" "$list.full"
        IFS=, read -ra arr < <(tr -d '\n' < "$list.full"; echo)
        nb=${#arr[@]}; out=""
        for f in "${arr[@]}"; do
            [ -n "$f" ] || continue
            d="$(dirname "$f")/thin_${mode}${n}"; mkdir -p "$d"
            if [ "$mode" = retry ]; then
                d="$(dirname "$f")/thin_retry"; mkdir -p "$d"; grep -F -f "$n" "$f" > "$d/$(basename "$f")" || true
                [ -s "$d/$(basename "$f")" ] || continue
            elif [ "$mode" = smoke ]; then
                k=$(( (n + nb - 1) / nb )); head -n "$k" "$f" > "$d/$(basename "$f")"
            else
                awk -v K="$n" 'NR % K == 1' "$f" > "$d/$(basename "$f")"
            fi
            out="${out:+$out,}$d/$(basename "$f")"
        done
        echo "$out" > "$list"
        echo "thinned $part ($mode $n): $(cat $(echo "$out" | tr ',' ' ') | wc -l) items"
    done
}

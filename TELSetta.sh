#The default command to run this program on a given client is:
#bash TELSetta.sh -c "7TCY" true -l "1"
#This remakes the 1TEL subunit, fuses it to your client once, and tests the different alignments of the polymers to see which is best.

TELSAM_version="1TEL"
space_group="9DOC"
pymol_setting="true"
linker_variant=""
degree_rotation=""
remake_TELSAM="false"
optimize_TELSAM="false"
exhaustive="false"
native_PDB=""
fusion_PDB=""
max_parallel_jobs="${TELSETTA_MAX_JOBS:-4}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
gene_designer="$script_dir/GeneDesigner2.exe"
run_id="$(date +'%Y%m%d_%H%M%S')_$$"

decimal_int() {
    local sign=1 digits=$1

    if [[ $digits == -* ]]; then
        sign=-1
        digits=${digits#-}
    elif [[ $digits == +* ]]; then
        digits=${digits#+}
    fi

    [[ $digits =~ ^[0-9]+$ ]] || return 1
    printf '%d\n' "$((sign * 10#$digits))"
}

if [[ ! "$max_parallel_jobs" =~ ^[1-9][0-9]*$ ]]; then
    echo "TELSETTA_MAX_JOBS must be a positive integer: $max_parallel_jobs" >&2
    exit 1
fi

if [ ! -x "$gene_designer" ]; then
    echo "GeneDesigner executable not found or not executable: $gene_designer" >&2
    exit 1
fi

while getopts "pt:c:s:l:u:d:oen:f:" flag
do
    case "${flag}" in
        p) pymol_setting="false";;
        t) TELSAM_version="${OPTARG}";;
        c) client="${OPTARG}";;
        s) client_start_residue="${OPTARG}";;
        l) linker_variant="${OPTARG}";;
        u) unit_cell_ab="${OPTARG}";;
        d) degree_rotation="${OPTARG}";;
        o) optimize_TELSAM="true";;
        e) exhaustive="true";;
        n) native_PDB="${OPTARG}";;
        f) fusion_PDB="${OPTARG}";;
        \?) echo "Invalid option: -$OPTARG" >&2; exit 1;;
    esac
done

client_name="${client##*/}"
job_directory="$script_dir/${TELSAM_version}-hlx-${client_name}/${run_id}/${linker_variant}"
mkdir -p -- "$job_directory"

if [ "$fusion_PDB" != "" ]; then
    cmd_base=(
    python ~/TELSAM-Fusion-Crystallography-with-Rosetta/start_TELSetta.py \
    -f "$fusion_PDB"    
    )
else
    cmd_base=(
        python ~/TELSAM-Fusion-Crystallography-with-Rosetta/start_TELSetta.py \
        -w "$job_directory" \
        -t "$TELSAM_version" \
        -c "$client" \
        -s "$client_start_residue" \
        -n "$native_PDB" \
    )
    if [[ "$unit_cell_ab" != *:* && "$degree_rotation" != *:* ]]; then
        cmd_base+=(
            -u "$unit_cell_ab" \
            -d "$degree_rotation" \
        )
    fi
fi

if [ "$optimize_TELSAM" = "true" ]; then
    cmd_base+=(-o)
fi
if [ "$exhaustive" = "true" ]; then
    cmd_base+=(-e)
fi

#If a range of unit cell abs and degrees of rotation are provided, test them in parallel
if [[ "$unit_cell_ab" == *:* && "$degree_rotation" == *:* ]]; then
    echo "Running start_TELSetta with sets of unit_cell_ab and degree_rotation ranges over several cores."
    IFS=: read -r unit_cell_ab_start unit_cell_ab_end <<< "$unit_cell_ab"
    IFS=: read -r degree_rotation_start degree_rotation_end <<< "$degree_rotation"

    degree_rotation_start=$(decimal_int "$degree_rotation_start") || {
        echo "Invalid degree rotation start" >&2
        exit 1
    }
    degree_rotation_end=$(decimal_int "$degree_rotation_end") || {
        echo "Invalid degree rotation end" >&2
        exit 1
    }

    if (( degree_rotation_end <= degree_rotation_start )); then
        echo "Degree rotation end must be greater than start" >&2
        exit 1
    fi

    ddeg=$((degree_rotation_end - degree_rotation_start))
    dcell=$((10#$unit_cell_ab_end - 10#$unit_cell_ab_start))

    if (( $dcell > $ddeg )); then
        if (( $dcell < 16)); then
            core_count=$dcell
        else
            core_count=16
        fi
        for ((core = 0; core < core_count; core++)); do
            (
                cell_start=$((10#$unit_cell_ab_start + dcell * core / core_count))
                cell_end=$((10#$unit_cell_ab_start + dcell * (core + 1) / core_count))
                echo "Launching $core/$core_count"
                cmd=("${cmd_base[@]}" -l "$linker_variant" -u "$cell_start:$cell_end" -d "$degree_rotation" -j "range_$core")
                echo "Running command: ${cmd[@]}"
                "${cmd[@]}"
            ) &

            while (( $(jobs -rp | wc -l) >= max_parallel_jobs )); do
                wait -n
            done
        done
    else
        if (( $ddeg < 16)); then
            core_count=$ddeg
        else
            core_count=16
        fi
        for ((core = 0; core < core_count; core++)); do
            (
                deg_start=$((degree_rotation_start + ddeg * core / core_count))
                deg_end=$((degree_rotation_start + ddeg * (core + 1) / core_count))
                echo "Launching $core/$core_count"
                cmd=("${cmd_base[@]}" -l "$linker_variant" -u "$unit_cell_ab" -d "$deg_start:$deg_end" -j "range_$core")
                echo "Running command: ${cmd[@]}"
                "${cmd[@]}"
            ) &

            while (( $(jobs -rp | wc -l) >= max_parallel_jobs )); do
                wait -n
            done
        done
    fi
    wait
fi
#If no linker variant of interest is provided, test all of them in parallel without posting them to PyMOL. Then, with the lowest-energy combinations from
#each of the fourteen linker variants, run a symmetric refinement and save the pdb.
if [ "$linker_variant" = "" ]; then
    echo "Running start_TELSetta for each linker variant (0/16)"

    for linker_variant in {0..16}; do
        (
            echo "Launching $linker_variant/16"
            cmd=("${cmd_base[@]}" -l "$linker_variant" -j "linker_$linker_variant")
            echo "Running command: ${cmd[@]}"
            "${cmd[@]}"
            #file="$HOME/TELSAM-Fusion-Crystallography-with-Rosetta/${linker_variant}/${linker_variant}_chart.json"
            #result=$(jq '
            #    [
            #        range(0; (.eoi | length)) as $i
            #        | {
            #            eoi: .eoi[$i],
            #            aboi: .aboi[$i],
            #            doi: .doi[$i]
            #            }
            #    ]
            #    | min_by(.eoi)
            #    ' "$file")
            #min_e=$(echo "$result" | jq -r '.eoi')
            #min_ab=$(echo "$result" | jq -r '.aboi')
            #min_d=$(echo "$result" | jq -r '.doi')
            fasta="$HOME/TELSAM-Fusion-Crystallography-with-Rosetta/${linker_variant}/${TELSAM_version}--${client_name}_${linker_variant}.fasta"
            fastout="$job_directory/${TELSAM_version}--${client_name}_${linker_variant}_gene.fasta"
            echo "fasta:$fasta fastout:$fastout"
            "$gene_designer" "$fasta" "$fastout" "None"
        ) &

        while (( $(jobs -rp | wc -l) >= max_parallel_jobs )); do
            wait -n
        done

    done

    wait

#If a linker variant is provided, connect to PyMOL. Run the stepper program if optimize is enabled. Otherwise, run the picker program.
else
    if [ "$pymol_setting" = "true" ]; then
        pymol ~/TELSAM-Fusion-Crystallography-with-Rosetta/start_pymol_server.pml &
        sleep 2
    fi

    cmd=("${cmd_base[@]}" -l "$linker_variant" -j "linker_$linker_variant")
    echo "Running command: ${cmd[@]}"
    "${cmd[@]}"
    fasta="$HOME/TELSAM-Fusion-Crystallography-with-Rosetta/${linker_variant}/${TELSAM_version}--${client_name}_${linker_variant}.fasta"
    fastout="$job_directory/${TELSAM_version}--${client_name}_${linker_variant}_gene.fasta"
    echo "fasta:$fasta fastout:$fastout"
    "$gene_designer" "$fasta" "$fastout" "None"
fi

for score_name in scores_file interfaced_scores_file; do
    combined_file="$job_directory/$score_name.txt"
    : > "$combined_file" || exit 1
    for job_file in "$job_directory/${score_name}_"*.txt; do
        [[ -f "$job_file" ]] || continue
        cat -- "$job_file" >> "$combined_file" || exit 1
    done
done
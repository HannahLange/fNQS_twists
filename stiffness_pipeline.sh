# The three stages of a stiffness campaign, shared by job_stiffness_L8.sh and
# job_stiffness_L12.sh.  Not a job script: it is sourced by those, which carry the
# SBATCH header and the lattice's own numbers.  Sourced, not executed, so that a
# failure anywhere stops the job rather than the subshell (`set -e` in the caller).
#
# Stage 'sweep'
#   Resumes the attractive-U foundation run to $N_STEPS_TOTAL steps with U = 0 left
#   out of the gradient (--exclude_training), then measures its observables again
#   with --no-pair_cheap.
#
#   Why exclude rather than drop: U = 0 is the one member of these sweeps that never
#   settled -- on the 12x12 its Var(E_loc)/N is 2.4e-1 against <= 3.9e-3 everywhere
#   else -- and it carries 1/13 of the gradient.  --exclude_training keeps it in the
#   batch and takes it out of the force only (per_system._flatten_blocks).  Removing
#   it from --values_a instead would rescale foundation_sbp.standardiser, so every
#   other system's conditioning vector would change meaning under a checkpoint
#   trained with the old one; it would also change N_mc, hence every observable file
#   stem, and the checkpointed sampler state would no longer fit the batch.
#
#   The extra steps APPEND to the curves the sweep already has (CheckpointRun resumes
#   on --load_checkpoint), so summary_U.pdf's curves page shows one continuous line
#   per system.  U = 0 keeps being sampled and keeps being written, so its curve goes
#   on -- it is simply no longer being descended, which is what makes it readable as
#   the diagnostic it is.  energy.npy, the batch-wide curve, steps at 5000: before it
#   is the mean over 13 systems and after it the mean over the 12 being trained.
#
#   --no-pair_cheap measures the full pair map, which is what n(k) needs: slot 1 of a
#   pair file is the one-body factor <c^dag_up(r+R) c_up(r)>, and a transform has no k
#   whose sum does not run over every displacement.  This REWRITES the run's measured
#   files on fresh samples -- that is what "measure again" means here.
#
# Stage 'flux'
#   One --mode flux run per U in $FLUX_U: 2*N_TWIST+1 twists about zero, each warm
#   started from the sweep's trained state at that U (--from_phase_diagram/--at folds
#   the FiLM conditioning at that point into the bias, so step 0 *is* the trained
#   state and the steps go into the flux response alone).
#
#   Measured with --measure_groups energy current current_full and nothing else:
#   E(theta), <dH/dtheta>, and the full dE/dtheta with its response term kept
#   separate.  Not 'translation', which is in TWIST_DEFAULT_GROUPS but is not what a
#   stiffness is fitted from.
#
#   Six U points by default, every second one of the sweep, at 1000 steps each, and
#   all of them off the checkpoint stage 'sweep' wrote -- see FLUX_FROM_STEP.
#
#   Each U writes a stamp under log_output/stamps/ when it finishes, and a U with a
#   stamp is skipped.  A flux run is NOT a resume (--from_phase_diagram starts the
#   step counter at 0), so without that a requeued job would retrain from scratch
#   every U it had already done.  Delete a stamp to force that U again.
#
#   A U that trained but died measuring leaves a finished checkpoint and no stamp.
#   Retraining it would restart the counter at 0 and then fail at the end with orbax's
#   "Checkpoint for step 1000 already exists", and would throw away good training on
#   the way.  So a run whose checkpoint is already at $FLUX_STEPS is MEASURED rather
#   than retrained: --load_checkpoint with --measure_only, which skips training and
#   writes no checkpoint.  A checkpoint at some other step is a half-trained run this
#   script will not guess about; it says so and stops.
#
# Knobs, all overridable from the environment:
#   STAGES      which stages to run           (default "sweep flux")
#   FLUX_U      which U points get a flux run (default -1 ... -12)
#   N_STEPS_TOTAL, FLUX_STEPS, N_TWIST, FLUX_MAX, FLUX_NMC, FLUX_NMC_MEASURE
#
# Resuming after a wall-clock kill: resubmit the same script.  'sweep' sees the
# checkpoint at $N_STEPS_TOTAL, trains 0 steps and goes straight to measuring; 'flux'
# skips every U that stamped.  Nothing is recomputed that was finished.

: "${L:?stiffness_pipeline.sh needs L}"
: "${NE:?needs NE}"
: "${SWEEP:?needs SWEEP, the trained --mode U run directory}"
: "${NMC_PER:?needs NMC_PER, the walkers per system of that run}"

T=${T:-1.0}
TPRIME=${TPRIME:-0.0}
U_VALUES=${U_VALUES:-"0.0 -1.0 -2.0 -3.0 -4.0 -5.0 -6.0 -7.0 -8.0 -9.0 -10.0 -11.0 -12.0"}
# every second point of the sweep: six flux runs, not twelve.  rho_s(|U|) is a smooth
# curve and six points resolve it; the odd U are there to be filled in later if the
# shape asks for them, by passing FLUX_U.
FLUX_U=${FLUX_U:-"-2.0 -4.0 -6.0 -8.0 -10.0 -12.0"}

# the network, which must match the trained sweep exactly or the warm start is a
# different architecture and --from_phase_diagram has nothing to copy into
NHEAD=${NHEAD:-16}
FWIDTH=${FWIDTH:-4}
NLAYERS=${NLAYERS:-6}
FILM_HIDDEN=${FILM_HIDDEN:-64}
ETA=${ETA:-0.005}

N_STEPS_TOTAL=${N_STEPS_TOTAL:-6000}     # the sweep's TOTAL, not the extra: it was at 5000

# 2*N_TWIST+1 twists over [-FLUX_MAX, FLUX_MAX] pi.  Small enough that the quartic
# term stays a correction, large enough that the current slope is resolved -- the
# error table in stiffness.py's docstring is the argument for these two numbers.
N_TWIST=${N_TWIST:-3}
FLUX_MAX=${FLUX_MAX:-0.05}
FLUX_NMC=${FLUX_NMC:-512}                # per twist, while training
FLUX_NMC_MEASURE=${FLUX_NMC_MEASURE:-8192}
FLUX_STEPS=${FLUX_STEPS:-1000}
# WHICH trained state the twists start from.  The default is the step stage 'sweep'
# leaves behind, so the twists are warm started from the 6000-step network and not
# from the 5000-step one the sweep had before this campaign.  It is passed to
# --from_step explicitly rather than left to warmstart.load_params' "the last one":
# the checkpoints are kept with keep=1, so the last one IS 6000 once stage 'sweep'
# has run -- and if it has not, naming the step makes the flux stage die at once
# with 'step 6000 is not in .../checkpoints (have [5000])' instead of quietly
# training twelve twists off the wrong state.
FLUX_FROM_STEP=${FLUX_FROM_STEP:-$N_STEPS_TOTAL}

STAGES=${STAGES:-"sweep flux"}
STAMPS=log_output/stamps
mkdir -p "$STAMPS"

HEAD_TAG=${HEAD_TAG:-sbp}                # how run_fnqs.py tags the ansatz in a name
NET_ARGS=(--nhead "$NHEAD" --f "$FWIDTH" --num_layers "$NLAYERS"
          --film_hidden "$FILM_HIDDEN" --add_pairing_bias 0 --eta "$ETA")

say() { printf '\n========  %s  ========\n\n' "$*"; }

# --------------------------------------------------------------------------- #
#  stage 'sweep'                                                              #
# --------------------------------------------------------------------------- #
if [[ " $STAGES " == *" sweep "* ]]; then
    [ -d "$SWEEP/checkpoints" ] || { echo "no trained sweep at $SWEEP/checkpoints" >&2; exit 1; }
    say "sweep: $SWEEP -> $N_STEPS_TOTAL steps without U=0 in the gradient, then measure"
    srun python run_fnqs.py \
        --L "$L" --Ne "$NE" --t "$T" --tprime "$TPRIME" \
        --mode U --values_a $U_VALUES --grid zip \
        --N_mc_per_system "$NMC_PER" \
        "${NET_ARGS[@]}" \
        --N_steps "$N_STEPS_TOTAL" \
        --load_checkpoint "$SWEEP/checkpoints" \
        --exclude_training 'U0.0_*' \
        --no-pair_cheap
fi

# --------------------------------------------------------------------------- #
#  stage 'flux'                                                               #
# --------------------------------------------------------------------------- #
if [[ " $STAGES " == *" flux "* ]]; then
    if [ ! -d "$SWEEP/checkpoints/$FLUX_FROM_STEP" ]; then
        echo "flux: $SWEEP/checkpoints has no step $FLUX_FROM_STEP -- run STAGES=sweep" >&2
        echo "first, or set FLUX_FROM_STEP to a step it does have:" >&2
        ls -1 "$SWEEP/checkpoints" >&2
        exit 1
    fi
    for U in $FLUX_U; do
        stamp="$STAMPS/flux_L${L}_Ne${NE}_U${U}.done"
        if [ -e "$stamp" ]; then
            say "flux U=$U: already done ($stamp) -- skipped"
            continue
        fi
        # the directory this U's run writes to, as run_fnqs.py names it
        run_dir="states/fNQS_flux_L${L}_Ne${NE}_U${U}_t${T}_tp${TPRIME}_tn0.0"
        run_dir="${run_dir}_Nmc${FLUX_NMC}_${HEAD_TAG}${NHEAD}_${FWIDTH}_${NLAYERS}_lr${ETA}"
        have=""
        if [ -d "$run_dir/checkpoints" ]; then
            have=$(ls -1 "$run_dir/checkpoints" 2>/dev/null | tr "\n" " ")
        fi

        if [ -d "$run_dir/checkpoints/$FLUX_STEPS" ]; then
            say "flux U=$U: already trained to $FLUX_STEPS steps -- measuring only"
            srun python run_fnqs.py \
                --L "$L" --Ne "$NE" --U "$U" --t "$T" --tprime "$TPRIME" --tn 0.0 \
                --mode flux --n_twist "$N_TWIST" --flux_max "$FLUX_MAX" \
                --N_mc_per_system "$FLUX_NMC" --N_mc_measure "$FLUX_NMC_MEASURE" \
                "${NET_ARGS[@]}" \
                --load_checkpoint "$run_dir/checkpoints" \
                --measure_only energy current current_full
        elif [ -n "$have" ]; then
            echo "flux U=$U: $run_dir/checkpoints holds step(s) [$have], not $FLUX_STEPS." >&2
            echo "That is a half-trained run.  Either set FLUX_STEPS to a step it has," >&2
            echo "or move the directory aside to train it again from the warm start." >&2
            exit 1
        else
            say "flux U=$U: $((2 * N_TWIST + 1)) twists, |theta| <= $FLUX_MAX pi, $FLUX_STEPS steps," \
                "from $SWEEP step $FLUX_FROM_STEP"
            srun python run_fnqs.py \
                --L "$L" --Ne "$NE" --U "$U" --t "$T" --tprime "$TPRIME" --tn 0.0 \
                --mode flux --n_twist "$N_TWIST" --flux_max "$FLUX_MAX" \
                --N_mc_per_system "$FLUX_NMC" --N_mc_measure "$FLUX_NMC_MEASURE" \
                --N_steps "$FLUX_STEPS" \
                "${NET_ARGS[@]}" \
                --from_phase_diagram "$SWEEP" --at "U=$U" --from_step "$FLUX_FROM_STEP" \
                --measure_groups energy current current_full
        fi
        date -Is > "$stamp"
    done
fi

say "done: stages [$STAGES]"

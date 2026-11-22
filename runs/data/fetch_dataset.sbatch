#!/usr/bin/env bash
#
# fetch_dataset.sbatch: pull one dataset's archives on a compute node.
#
#   sbatch --job-name=dl-vidor runs/data/fetch_dataset.sbatch vidor
#   sbatch --job-name=dl-vidvrd runs/data/fetch_dataset.sbatch vidvrd
#
# Why a job and not a login-node loop: two reasons.
# Sherlock's own rules (/etc/agents/AGENTS.md) forbid heavy work on the
# login node, and 29 GB over eight archives is heavy. And `curl` is blocked
# in the interactive shell, while a compute node runs an ordinary shell, so
# the job can fetch what the login node cannot.
#
# Every dataset here is on a host that needs no new permission. huggingface.co
# serves VidOR and VidVRD in full, video included (checked with the
# HuggingFace API, not assumed from a project page).
#
# Resumable: `curl -C -` continues a part-file, so a job that hits
# the wall clock is re-submitted rather than restarted. Nothing is unpacked
# here: unpacking is a separate step, because a half-unpacked archive is
# harder to detect than a half-downloaded one.
#
#SBATCH --partition=normal
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
#SBATCH --output=logs/fetch-%x-%j.out
#SBATCH --error=logs/fetch-%x-%j.err

set -uo pipefail

DS="${1:?usage: sbatch runs/data/fetch_dataset.sbatch <dataset>}"
# Slurm copies the script to its spool directory, so BASH_SOURCE points at
# /var/spool/slurmd and not at the repository. SLURM_SUBMIT_DIR is where sbatch
# was invoked, and the fallback
# keeps the script runnable as a plain bash script too.
ROOT="${THESIS_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
[[ -d "${ROOT}/eval/datasets/routes" ]] || {
    echo "fetch: ${ROOT} is not the repository root (no eval/datasets/routes)." >&2
    echo "       Submit from the repository root, or set THESIS_ROOT." >&2
    exit 2
}
DEST="${ROOT}/data/video/${DS}/raw"
MANIFEST="${ROOT}/eval/datasets/routes/${DS}.manifest"

say  () { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn () { printf '[%s] WARNING: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }

[[ -r "${MANIFEST}" ]] || { warn "no manifest at ${MANIFEST}"; exit 2; }
mkdir -p "${DEST}" "${ROOT}/logs"

say "dataset ${DS}"
say "into    ${DEST}"
say "manifest $(grep -cvE '^\s*(#|$)' "${MANIFEST}") file(s)"

ok=0; failed=0; skipped=0
while read -r url; do
    [[ -z "${url}" || "${url}" =~ ^[[:space:]]*# ]] && continue
    # A line may carry an explicit output name: "<url> <name>". Without one the
    # name is the URL's basename, which can lose files in silence: every Google
    # Drive URL is ".../download?id=...", so all four
    # Something-Else parts resolved to "download" and the last three were
    # skipped as "already present".
    read -r url name <<< "${url}"
    [[ -n "${name}" ]] || name="$(basename "${url%%\?*}")"
    out="${DEST}/${name}"

    # A complete file is left alone. A part-file is continued. curl writes
    # into "${out}.part", and the job renames it only when curl succeeds.
    if [[ -s "${out}" ]]; then
        say "have ${name} ($(du -h "${out}" | cut -f1))"
        skipped=$((skipped + 1)); continue
    fi

    say "fetching ${name}"
    if curl -fL --retry 5 --retry-delay 10 -C - "${url}" -o "${out}.part" \
            && mv -f "${out}.part" "${out}"; then
        say "got ${name} ($(du -h "${out}" | cut -f1))"
        ok=$((ok + 1))
    else
        warn "failed ${name}"
        failed=$((failed + 1))
    fi
done < "${MANIFEST}"

say "done: ${ok} fetched, ${skipped} already present, ${failed} failed"
say "total on disk: $(du -sh "${DEST}" 2>/dev/null | cut -f1)"

# The count is the result, so it is written where the lock board can read it.
{
    echo "dataset=${DS}"
    echo "measured_on=$(date +%Y-%m-%d)"
    echo "fetched=${ok} skipped=${skipped} failed=${failed}"
    echo "bytes=$(du -sb "${DEST}" 2>/dev/null | cut -f1)"
    echo "files=$(find "${DEST}" -maxdepth 1 -type f | wc -l)"
} > "${ROOT}/eval/datasets/routes/${DS}.fetched"

[[ "${failed}" -eq 0 ]] || exit 1

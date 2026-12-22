#!/usr/bin/env bash
# Download, verify and extract the Isaac Sim asset pack to ~/isaac_sim_assets (about 100 GB extracted; the downloads need
# about 160 GB of temporary space, because the parts are joined into one archive).
#   scripts/get_isaac_assets.sh [--downloads DIR] [--target DIR]
# Resumes interrupted downloads. An asset pack that is already there (e.g. 6.0) is kept: packs have separate folders.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/isaacsim_release.sh"
TARGET="${HOME}/isaac_sim_assets"; DOWNLOADS="${HOME}/Downloads/isaacsim"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --downloads) DOWNLOADS="$2"; shift 2 ;;
        --target) TARGET="$2"; shift 2 ;;
        -h|--help) sed -n "2,5p" "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done
ROOT="${TARGET}/Assets/Isaac/${AGISIM_ISAACSIM_VERSION%.*}"
[[ -d "${ROOT}/Isaac" ]] && { echo "Asset pack already extracted: ${ROOT}"; exit 0; }
mkdir -p "$DOWNLOADS" "$TARGET"; parts=()
for i in "${!AGISIM_ASSET_MD5[@]}"; do
    name="${AGISIM_ASSET_PREFIX}.$(printf %03d $((i + 1))).zip"; file="${DOWNLOADS}/${name}"; parts+=("$file")
    if [[ ! -f "${file}.ok" ]]; then
        echo "Downloading ${name}"
        curl -fL -C - --retry 20 --retry-delay 15 -o "$file" "${AGISIM_ISAACSIM_URL}/${name}"
        echo "${AGISIM_ASSET_MD5[$i]}  ${file}" | md5sum -c - || { echo "Delete ${file} and run this script again." >&2; exit 1; }
        touch "${file}.ok"
    fi
done
# The parts are one ZIP64 archive cut into pieces.
echo "Joining and extracting to ${TARGET}"
joined="${DOWNLOADS}/${AGISIM_ASSET_PREFIX}.zip"; cat "${parts[@]}" > "$joined"
# Extract to a temporary folder, so an interrupted run never looks like a complete pack. Running again continues.
partial="${TARGET}/.partial-${AGISIM_ISAACSIM_VERSION}"; unzip -q -n "$joined" -d "$partial"; rm "$joined"
source_root="${partial}/Assets/Isaac/${AGISIM_ISAACSIM_VERSION%.*}"
[[ -d "${source_root}/Isaac" ]] || { echo "Unexpected archive layout: ${source_root}/Isaac not found" >&2; exit 1; }
mkdir -p "$(dirname "$ROOT")"; mv "$source_root" "$ROOT"
rmdir -p --ignore-fail-on-non-empty "$(dirname "$source_root")" 2>/dev/null || true
echo "Asset root: ${ROOT}"

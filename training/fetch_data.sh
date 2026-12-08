#!/usr/bin/env bash
set -euo pipefail

# Download upstream assets only. The SMPL model files are supplied locally.
cd "$(dirname "$0")/.."
data=${1:-.cache/data}
mkdir -p "$data"

fetch_archive() {
    local id=$1 output=$2
    if [[ ! -s $output ]]; then
        uvx gdown "https://drive.google.com/uc?id=$id" -O "$output.part"
        mv "$output.part" "$output"
    fi
}

fetch_archive 1RdA4L6Fy50VsKZ8k7ySp5ps5YtWoHSgs "$data/hood.archive"
fetch_archive 1NfxAeaC2va8TWMjiO_gbAcVPnZ8BYFPD "$data/contourcraft.archive"
unzip -oq "$data/hood.archive" 'hood_data/aux_data/garments_dict.pkl' -d "$data"
unzip -oq "$data/contourcraft.archive" 'ccraft_data/aux_data/garment_dicts/smpl/*' -d "$data"

revision=2386902f7686599f01c31dbdd8377a8cfe4e04ca
curl -fLsS --retry 2 "https://api.github.com/repos/isantesteban/vto-dataset/git/trees/$revision?recursive=1" |
    jq -er '.tree[].path | select(test("^tshirt/simulations/tshirt_shape00_.*[.]pkl$"))' > "$data/vto-files.txt"
if [[ $(wc -l < "$data/vto-files.txt") -ne 56 ]]; then
    echo "Expected 56 VTO motion files" >&2
    exit 1
fi
while IFS= read -r path; do
    output="$data/${path##*/}"
    if [[ ! -s $output ]]; then
        curl -fLsS --retry 2 "https://raw.githubusercontent.com/isantesteban/vto-dataset/$revision/$path" \
            -o "$output.part"
        mv "$output.part" "$output"
    fi
done < "$data/vto-files.txt"

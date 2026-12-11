#!/bin/bash
# Downloads the monthly MERIDA-HRES 2 m temperature files (June-August) from the RSE SFTP server.
# Access to MERIDA is granted by RSE on request: put YOUR credentials in the environment,
# never in this file:
#   export MERIDA_USER=...  MERIDA_PASSWORD=...
#   ./download_MERIDA_T2.sh [first_year] [last_year]      (default 1986 2024)
# Files are saved in $SRDRN_DATA_DIR/MERIDA/raw (default: Data_preparation/work/MERIDA/raw).
set -euo pipefail
: "${MERIDA_USER:?set MERIDA_USER}" "${MERIDA_PASSWORD:?set MERIDA_PASSWORD}"
Y0="${1:-1986}"; Y1="${2:-2024}"
OUT="${SRDRN_DATA_DIR:-$(cd "$(dirname "$0")" && pwd)/work}/MERIDA/raw"
mkdir -p "$OUT"
URL="sftp://merida-sftp.rse-web.it:/merida/METEO/Output/ope/WRFAMEZ/ECMWF/hres"
for y in $(seq "$Y0" "$Y1"); do
  for m in 06 07 08; do
    f="MERIDA_HRES_T2_${y}${m}.nc"
    [ -s "$OUT/$f" ] && { echo "skip $f"; continue; }
    curl -k "$URL/${y}${m}/T2/$f" --user "${MERIDA_USER}:${MERIDA_PASSWORD}" -o "$OUT/$f"
  done
done

#!/usr/bin/env bash
# Extract the raw Amap POI .rar archives that the POI rebuild needs.
#
# Each archive is unpacked into <extracted_root>/<year>/<archive name without
# .rar> (a FileGDB folder). Unpacking goes to a ".partial" folder renamed on
# success, so the script is resumable. Archives of categories excluded from
# the design (road furniture, place names, public facilities, events, indoor,
# access facilities) are skipped.
#
# Extractor: Bandizip's command line (default; decodes the GBK names inside
# the archives) or libarchive's bsdtar (ships with Anaconda; fails on some
# large 2024 tables with "Write failed: Invalid argument").
#
# Usage: extract_poi_rars.sh <raw_root> <extracted_root> [bandizip|<path to bsdtar>]
set -euo pipefail
raw_root=$1
extracted_root=$2
tool=${3:-bandizip}
excluded='道路附属设施|地名地址信息|公共设施|事件活动|室内设施|通行设施'

# /e/Data/x -> E:\Data\x (no cygpath: Anaconda's MSYS cygpath maps /e under its own prefix)
winpath() {
  case "$1" in
    /[a-zA-Z]/*) local drive=${1:1:1}; local rest=${1:2}; echo "${drive^^}:${rest//\//\\}" ;;
    *) echo "$1" ;;
  esac
}

find "$raw_root" -name '*.gdb.rar' | sort | while read -r archive; do
  name=$(basename "$archive" .rar)
  if echo "$name" | grep -Eq "$excluded"; then
    echo "skip (excluded category): $name"
    continue
  fi
  year=$(echo "$name" | grep -oE '20[12][0-9]' | head -1)
  target="$extracted_root/$year/$name"
  if [ -d "$target" ]; then
    echo "done already: $target"
    continue
  fi
  rm -rf "$target.partial"
  mkdir -p "$target.partial"
  echo "extracting $archive"
  start=$(date +%s)
  if [ "$tool" = bandizip ]; then
    bandizip.exe x -y "-o:$(winpath "$target.partial")" "$(winpath "$archive")"
  else
    "$tool" -xf "$archive" -C "$target.partial"
  fi
  # The archive holds one top folder (the FileGDB); promote it to the target.
  inner=$(find "$target.partial" -mindepth 1 -maxdepth 1 -type d)
  if [ "$(echo "$inner" | grep -c .)" -ne 1 ] || [ -z "$(ls "$inner"/*.gdbtable 2>/dev/null)" ]; then
    echo "  unexpected layout in $target.partial" >&2
    exit 1
  fi
  mv "$inner" "$target"
  rmdir "$target.partial"
  echo "  -> $target ($(( $(date +%s) - start ))s, $(du -sh "$target" | cut -f1))"
done
echo "all archives extracted"

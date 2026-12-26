#!/usr/bin/env bash
# Packs a prepared question set for the evidence workflow (input `set`), encrypted, in parts of 45 MB.
# Usage: pack_set.sh <set folder> <set name> <key file> <output folder>
# The output folder is the bench-data branch of the source repository: parts plus SHA256SUMS.
set -euo pipefail
src=$1 name=$2 key=$3 out=$4
test -s "$src/questions.jsonl" && test -s "$src/chats.jsonl" && test -s "$key"
mkdir -p "$out"
if compgen -G "$out/$name.tgz.enc.*" > /dev/null; then echo "$name is already packed in $out" >&2; exit 1; fi
tar czf - -C "$src" . | openssl enc -aes-256-cbc -pbkdf2 -salt -pass "file:$key" | split -b 45M -d -a 3 - "$out/$name.tgz.enc."
cd "$out"
sha256sum -- "$name".tgz.enc.* | sed 's/ \*/  /' >> SHA256SUMS
wc -l SHA256SUMS

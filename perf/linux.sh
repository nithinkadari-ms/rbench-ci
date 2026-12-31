#!/bin/bash
# usage: linux.sh PART   one part of the comparison on this machine; every reply is compared with the commit before on the same machine
set -e
grep -m1 'model name' /proc/cpuinfo; nproc; free -m | sed -n 2p; cat /sys/kernel/mm/transparent_hugepage/enabled
chmod -R +x kit; export CONTEXTUAL__PARSER__MODELS_DIR="$PWD/.models" CONTEXTUAL__RENDER__DOCX_RENDERER="$PWD/kit/renderers/wordcraft-cli" CONTEXTUAL__RENDER__PPTX_RENDERER="$PWD/kit/renderers/deckcraft-cli"
kit/envtool > settings.json; python3 -c "import json; c = json.load(open('settings.json')); print({k: c['config']['parser'][k] for k in ('warm_workers', 'file_threads')}, c['config']['limits']['worker_memory_mb'], [e for e in c['env'] if 'TUNABLES' in e[0]])"
C() { w=$1; l=$2; shift 2; python3 ci/perf/compare.py kit/corpus out.jsonl $l --worker kit/$w --settings settings.json --first base "$@"; }
case $1 in
one) C worker base --old; C new new; C worker again --old;;
two) C worker base --old; C new new_two --at-once 2; C new new_four --at-once 4 --set parser.warm_workers=4; C new new_four_1t --at-once 4 --set parser.warm_workers=4 --set parser.file_threads=1;;
dense) python3 ci/perf/dense.py kit/corpus; for f in base new; do w=$f; o=; [ $f = base ] && w=worker && o=--old; C $w $f $o --kinds dense --fresh --keep replies; done; python3 ci/perf/why.py replies;;
load) C worker base --old; C new new_slow --at-once 4 --load 4 --set parser.warm_workers=4;;
final) C worker base --old; C new new; C worker base_slow --old --at-once 4 --load 4 --set parser.warm_workers=4; C new new_slow --at-once 4 --load 4 --set parser.warm_workers=4;;
slow) C worker base --old; C worker base_slow --old --at-once 4 --load 4 --set parser.warm_workers=4; C new new_slow --at-once 4 --load 4 --set parser.warm_workers=4;;
esac

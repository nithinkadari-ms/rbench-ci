#!/bin/bash
# usage, from the top folder: vb/ci/push.sh data MESSAGE | build PROGRAMS MESSAGE | run PLANS MESSAGE   (vb/ci/state holds DATA run and BINS)
export GH_TOKEN=$(gh auth token --user nithinkadari-ms); R=nithinkadari-ms/rbench-ci; k=$1; shift; . vb/ci/state; mkdir -p .github/workflows
n=0; for r in $(gh api "repos/$R/actions/runs?per_page=60" --jq '.workflow_runs[]|select(.status!="completed")|select(.head_branch|startswith("vec-"))|.id'); do n=$(( n + $(gh run view $r -R $R --json jobs --jq '[.jobs[]|select(.status!="completed")]|length') )); done
want=1; [ $k = run ] && want=$(echo "$1" | tr ',' '\n' | wc -l); [ $((n + want)) -le ${ROOM:-5} ] || { echo "$n machines held, $want wanted: not started"; exit 1; }
case $k in data) cp vb/ci/data.yml .github/workflows/vec.yml;; build) sed "s/@@PROGS@@/$1/" vb/ci/build.yml > .github/workflows/vec.yml; shift;; run) sed "s/@@PLANS@@/$1/; s/@@BINS@@/$BINS/; s/@@DATA@@/$DATA/" vb/ci/run.yml > .github/workflows/vec.yml; shift;; esac
git add -A 2>/dev/null; git commit -q --allow-empty -m "$1" 2>/dev/null; git -c credential.helper= -c credential.helper='!f() { echo username=x-access-token; echo "password=$GH_TOKEN"; }; f' push -q origin HEAD:vec-fair 2>&1 | grep -v remote; h=$(git rev-parse HEAD)
for i in 1 2 3 4 5 6; do sleep 4; r=$(gh run list -R $R -b vec-fair -c $h -L 1 --json databaseId --jq '.[0].databaseId'); [ -n "$r" ] && break; done; echo "run $r"

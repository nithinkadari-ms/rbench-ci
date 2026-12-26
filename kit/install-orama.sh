#!/usr/bin/env bash
set -euo pipefail

pin=b030e1bd1d330327bad1483f2d9c88a9ea0d493c
version=3.2.0
upstream=https://github.com/oramasearch/orama.git
src="$RUNNER_TEMP/orama-source"
git init -q "$src"
git -C "$src" fetch --depth=1 "$upstream" "$pin"
git -C "$src" checkout --detach -q FETCH_HEAD
test "$(git -C "$src" rev-parse HEAD)" = "$pin"
packages=(orama plugin-data-persistence)
for p in "${packages[@]}"; do
  test "$(node -p "require('$src/packages/$p/package.json').version")" = "$version"
done

# Both npm artifacts must identify a source tree equivalent for the two benchmarked packages.
use_npm=true
heads=()
for p in "${packages[@]}"; do
  head="$(npm view "@orama/$p@$version" gitHead --fetch-retries=1 --fetch-timeout=15000 2>/dev/null || true)"
  if [[ ! "$head" =~ ^[0-9a-f]{40}$ ]]; then
    use_npm=false
    break
  fi
  if [[ "$head" != "$pin" ]]; then
    if ! git -C "$src" fetch --depth=1 "$upstream" "$head" ||
       ! git -C "$src" diff --quiet "$pin" "$head" -- "packages/$p" .swcrc; then
      use_npm=false
      break
    fi
  fi
  heads+=("$head")
done

if "$use_npm"; then
  npm install --ignore-scripts --no-audit --no-fund --no-save \
    "@orama/orama@$version" "@orama/plugin-data-persistence@$version"
  printf '{"version":"%s","reviewed_commit":"%s","installation":"npm","core_git_head":"%s","plugin_git_head":"%s"}\n' \
    "$version" "$pin" "${heads[0]}" "${heads[1]}" > "$KBX_BUILD_INFO"
else
  corepack enable
  (cd "$src" && pnpm --filter @orama/orama --filter @orama/plugin-data-persistence install --frozen-lockfile &&
    pnpm --filter @orama/orama build && pnpm --filter @orama/plugin-data-persistence build)
  mkdir -p node_modules/@orama
  for p in "${packages[@]}"; do ln -s "$src/packages/$p" "node_modules/@orama/$p"; done
  printf '{"version":"%s","reviewed_commit":"%s","installation":"pinned source"}\n' "$version" "$pin" > "$KBX_BUILD_INFO"
fi
for p in "${packages[@]}"; do
  test "$(node -p "require('./node_modules/@orama/$p/package.json').version")" = "$version"
done

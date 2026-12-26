#!/usr/bin/env bash
set -euo pipefail

pin=44a2af8770df57dd8090788952a9b01a590c54a6
version=6.6.0
cdn=https://cdn.crate.io/downloads/releases
dist="$RUNNER_TEMP/crate-dist"
archive="$RUNNER_TEMP/crate.tar.gz"
mkdir -p "$dist"

prepare_archive() {
  tar -xzf "$1" -C "$dist"
  home="$(find "$dist" -maxdepth 2 -type d -name bin -printf '%h\n' | head -n 1)"
  test -n "$home" && test -x "$home/bin/crate"
}

publish_info() {
  local installation="$1"
  local source="$2"
  local banner
  banner="$("$home/bin/crate" -v 2>&1)"
  printf '%s\n' "$banner"
  [[ "$banner" == *"$version"* && "$banner" == *"${pin:0:7}"* ]] || return 1
  printf 'KBX_CRATE_HOME=%s\nKBX_CRATE_INSTALL=%s\n' "$home" "$installation" >> "$GITHUB_ENV"
  printf '{"version":"%s","reviewed_commit":"%s","installation":"%s","source":"%s"}\n' \
    "$version" "$pin" "$installation" "$source" > out/build-info.json
}

if [[ "$1" == binary ]]; then
  # Nightly names contain the git hash. The stable release can share the version
  # number with a different commit, so check the executable before accepting it.
  filename="$(curl -fsSL --max-time 15 "$cdn/nightly/" |
    grep -oE "crate-6\.6\.0-[0-9-]+-${pin:0:7}\.tar\.gz" | sort -u | tail -n 1 || true)"
  if [[ -n "$filename" ]]; then
    candidate="$cdn/nightly/$filename"
  else
    candidate="$cdn/cratedb/x64_linux/crate-$version.tar.gz"
  fi
  if curl -fsSL --max-time 90 "$candidate" -o "$archive" &&
     prepare_archive "$archive" && publish_info "published archive" "$candidate"; then
    echo 'matched=true' >> "$GITHUB_OUTPUT"
    exit 0
  fi
  echo "No published archive verified at ${pin:0:7}; build the pin."
  echo 'matched=false' >> "$GITHUB_OUTPUT"
  exit 0
fi

src="$RUNNER_TEMP/crate-source"
git init -q "$src"
git -C "$src" fetch --depth=1 https://github.com/crate/crate.git "$pin"
git -C "$src" checkout --detach -q FETCH_HEAD
test "$(git -C "$src" rev-parse HEAD)" = "$pin"
# Use the JDK from setup-java also for the jlink image. This avoids fetching a
# second architecture-specific JDK and keeps the distribution's startup script.
mkdir -p "$src/jlink-jdk/target"
ln -s "$JAVA_HOME/jmods" "$src/jlink-jdk/target/jdk-27.0.1.1+4-jmods"
(cd "$src" && ./mvnw -B -T 2 -pl app -am package -Dmaven.test.skip=true \
  -Dtoolchain.skip=true -Dcheckstyle.skip=true -Dforbiddenapis.skip=true \
  -Dmaven.javadoc.skip=true -Djacoco.skip=true)
archive="$(find "$src/app/target" -maxdepth 1 -name "crate-$version-*-${pin:0:7}*.tar.gz" -print -quit)"
test -n "$archive"
dist="$RUNNER_TEMP/crate-source-dist"
mkdir -p "$dist"
prepare_archive "$archive"
publish_info 'pinned source' https://github.com/crate/crate

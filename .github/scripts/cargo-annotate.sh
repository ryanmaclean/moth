#!/usr/bin/env bash
# cargo-annotate.sh — run a cargo command inside the builder image and
# surface the last ~20 lines of output as ::error:: GitHub annotations
# on non-zero exit. Used by every cargo step in rust.yml, release.yml,
# and cross-check.yml so the failure reason shows on the PR checks
# page without needing log auth.
#
# Usage:
#   cargo-annotate.sh <label> <cargo-args...>
# Example:
#   cargo-annotate.sh clippy clippy --workspace --locked -- -D warnings
#
# Assumes:
#   - $PWD is the workspace root (mounted into the container at /work).
#   - The docker image `agent-builder` exists (built by the calling
#     workflow with `docker build --target builder -t agent-builder .`).
#
# Extra `docker run` flags may be passed via $DOCKER_RUN_EXTRA (e.g.
# `-e CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=...`). Most env is
# already baked into the builder image.

set -u


# Registry cache preparation is explicit; later build commands remain offline.
# This legacy Bash adapter is extended in place. No workflow is admitted merely
# because this source migration exists.
UPSTREAM_ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)" || exit 1
export CARGO_HOME="$UPSTREAM_ROOT/.moth-cargo"
UPSTREAM_MANIFEST="$UPSTREAM_ROOT/packaging/upstream-sources.json"

upstream_digest() {
  if command -v sha256 >/dev/null 2>&1; then sha256 -q "$1"
  elif command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

upstream_verify() {
  command -v jq >/dev/null
  test -d "$CARGO_HOME"
  test ! -L "$CARGO_HOME"
  test ! -e "$CARGO_HOME/config"
  test ! -e "$CARGO_HOME/config.toml"
  jq -j '.lockfile' "$UPSTREAM_MANIFEST" > "$CARGO_HOME/expected.lock"
  cmp "$UPSTREAM_ROOT/Cargo.lock" "$CARGO_HOME/expected.lock"
  cargo metadata --locked --offline --format-version 1 > "$CARGO_HOME/metadata.json"
  jq -e --slurpfile expected "$UPSTREAM_MANIFEST" '
    ([.packages[] | select(.source != null) | {name,version,source}] | sort_by(.name,.version))
    == ($expected[0].packages | map({name,version,source}) | sort_by(.name,.version))
  ' "$CARGO_HOME/metadata.json" >/dev/null
  jq -r '.packages[] | [.name,.version,.checksum] | @tsv' "$UPSTREAM_MANIFEST" > "$CARGO_HOME/packages.tsv"
  while IFS="$(printf '\t')" read -r name version checksum; do
    manifest=$(jq -er --arg n "$name" --arg v "$version" '
      [.packages[] | select(.name==$n and .version==$v) | .manifest_path]
      | if length==1 then .[0] else error("ambiguous package") end' "$CARGO_HOME/metadata.json")
    source=${manifest%/Cargo.toml}
    case "$source" in "$CARGO_HOME"/registry/src/*/"$name-$version") ;; *) return 1 ;; esac
    test -d "$source"
    test ! -L "$source"
    test "$(cd "$source" && pwd -P)" = "$source"
    archive="$CARGO_HOME/registry/cache/${source#"$CARGO_HOME/registry/src/"}"
    archive="$archive.crate"
    test -f "$archive"
    test ! -L "$archive"
    test "$(upstream_digest "$archive")" = "$checksum"
    inspect=$(mktemp -d "$CARGO_HOME/.verify.XXXXXX")
    # The package bytes are lock-authenticated before archive interpretation.
    # Refuse links/special entries and paths escaping the package root.
    tar -tf "$archive" > "$inspect/names"
    test -s "$inspect/names"
    awk -v root="$name-$version" '
      index($0, root "/") != 1 {bad=1}
      {n=split($0,a,"/"); for(i=1;i<=n;i++) if(a[i]=="..") bad=1}
      END {exit bad}' "$inspect/names"
    tar -tvf "$archive" > "$inspect/types"
    awk 'substr($0,1,1)!="-" && substr($0,1,1)!="d" {bad=1} END {exit bad}' "$inspect/types"
    tar -xf "$archive" -C "$inspect"
    test -d "$inspect/$name-$version"
    find "$source" -type l -print > "$inspect/cache-links"
    test ! -s "$inspect/cache-links"
    # Cargo adds only .cargo-ok; all upstream files and extra files are compared.
    diff -r -x .cargo-ok "$inspect/$name-$version" "$source"
    rm -rf "$inspect"
  done < "$CARGO_HOME/packages.tsv"
}

upstream_prepare() {
  test ! -L "$CARGO_HOME"
  mkdir -p "$CARGO_HOME"
  test ! -e "$CARGO_HOME/config"
  test ! -e "$CARGO_HOME/config.toml"
  jq -j '.lockfile' "$UPSTREAM_MANIFEST" > "$CARGO_HOME/expected.lock"
  cmp "$UPSTREAM_ROOT/Cargo.lock" "$CARGO_HOME/expected.lock"
  cargo fetch --locked
  upstream_verify
}

upstream_path() {
  name="$1"
  relative="$2"
  case "$relative" in ""|/*|*..*|*//*|*\\*) return 1 ;; esac
  base=$(jq -er --arg name "$name" '
    [.packages[] | select(.name==$name and .source != null) | .manifest_path]
    | if length==1 then .[0] else error("ambiguous package") end' "$CARGO_HOME/metadata.json")
  base=${base%/Cargo.toml}
  case "$base" in "$CARGO_HOME"/registry/src/*) ;; *) return 1 ;; esac
  test -f "$base/$relative"
  test ! -L "$base/$relative"
  printf '%s\n' "$base/$relative"
}

upstream_notices() {
  target="$1"
  test ! -e "$target"
  mkdir -p "$target"
  test "$(wc -l < packaging/native-notice-files.txt)" -eq 14
  test "$(sort -u packaging/native-notice-files.txt | wc -l)" -eq 14
  while IFS= read -r logical; do
    case "$logical" in upstream/*) ;; *) return 1 ;; esac
    rest=${logical#upstream/}; package=${rest%%/*}; relative=${rest#*/}
    source=$(upstream_path "$package" "$relative")
    mkdir -p "$target/$(dirname "$logical")"
    cp "$source" "$target/$logical"
    cmp "$source" "$target/$logical"
  done < packaging/native-notice-files.txt
  cp packaging/native-notice-files.txt "$target/FILES.txt"
}

case "${1:-}" in
  --upstream-prepare)
    set -e; cd "$UPSTREAM_ROOT"; upstream_prepare; exit 0 ;;
  --upstream-verify)
    set -e; cd "$UPSTREAM_ROOT"; upstream_verify; exit 0 ;;
  --upstream-path)
    set -e; cd "$UPSTREAM_ROOT"; upstream_verify; upstream_path "$2" "$3"; exit 0 ;;
  --upstream-notices)
    set -e; cd "$UPSTREAM_ROOT"; upstream_verify; upstream_notices "$2"; exit 0 ;;
esac

set -o pipefail
LABEL="${1:?label required}"
shift

LOG="/tmp/cargo-${LABEL}.log"
mkdir -p "$(dirname "$LOG")"

# shellcheck disable=SC2086
docker run --rm \
  -v "$PWD:/work" -w /work \
  ${DOCKER_RUN_EXTRA:-} \
  agent-builder \
  bash -c 'set -e; .github/scripts/cargo-annotate.sh --upstream-prepare; export CARGO_HOME=/work/.moth-cargo; cargo "$@"' bash "$@" 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}

echo "::notice::cargo $LABEL exit=$RC ($(wc -l <"$LOG") log lines)"

if [ "$RC" -ne 0 ]; then
  echo "::group::tail of cargo $LABEL log"
  tail -120 "$LOG"
  echo "::endgroup::"
  echo "::error::cargo $LABEL failed (exit $RC); see tail above"
  # GitHub annotations are single-line; escape newlines/CRs/percents.
  tail -20 "$LOG" | sed 's/%/%25/g; s/\r/%0D/g' | while IFS= read -r line; do
    [ -n "$line" ] && echo "::error::$line"
  done
fi

exit "$RC"


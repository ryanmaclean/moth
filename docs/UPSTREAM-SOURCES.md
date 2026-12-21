# Locked upstream inputs

The repository contains no vendor tree. Cargo.lock and all dependency
features are unchanged. packaging/upstream-sources.json records the exact
lockfile and the12 registry archive digests independently checked against the
registry index. Updating dependencies requires updating and reviewing both.

On a separately admitted build host, the existing cargo adapter's
--upstream-prepare subcommand fetches locked packages into .moth-cargo,
compares the resolved external name/version/source set, verifies all archive
checksums, rejects archive links/escaping paths, and compares extracted
upstream files to Cargo's source cache (apart from Cargo's .cargo-ok marker).
A mismatched source file or extra file fails. This private cache must have
one owner; no concurrent or hostile writer is supported.

Builds use the same cache with --locked --frozen --offline. Each adapter
invocation revalidates before building; Docker, native Darwin/FreeBSD and
release/scanner consumers explicitly provision their cache. This preserves
offline compilation after the explicit network fetch, not an offline
first-ever checkout. An admitted pre-populated cache can be verified with
--upstream-verify without fetching.

The14 native notice paths now use logical upstream/<crate>/<path> names.
--upstream-notices resolves them against verified registry packages, copies
the exact files, and compares bytes. Tar verification regenerates expected
notices from the same pinned packages; OCI parity compares the resulting
tar payload. C-library scanning derives versions from those same sources.
No legal notice is dropped.

The existing shell adapter is extended in place; registry subcommands use
POSIX sh. jq code is MIT; its selected binary/dependency/tool chain and every
other host utility still require admission. Historical GNU/QEMU workflows
remain nonqualified under the strict user policy and must not be dispatched
or triggered by publishing this candidate. This migration does not change
static native dependencies, TLS semantics, cargo-deny policy or runtime
licenses. No execution acceptance is claimed.


# Security Policy

`tensorblood` is early v0.1 pre-alpha software. It is not production-ready and has not been
independently audited.

The default `tensorblood` package and its `src/` tree are zero-FFI. The optional
`tensorblood.accelerate` package under `backends/accelerate/` links trusted native CBLAS code
(Apple Accelerate on macOS, OpenBLAS on Linux) with host process privileges and is explicitly
opt-in through `allow_ffi: true`; it is not sandboxed. Consumers must review that trust boundary
before enabling it.

## Reporting a vulnerability

Do not open a public issue for a potentially exploitable vulnerability. Report it privately via
GitHub's security advisory form:
https://github.com/KhalidAlnujaidi/tensorblood/security/advisories/new

Include the affected commit or version, platform/toolchain, a minimal reproduction, and the
expected impact. If private reporting is unavailable, open a minimal issue without exploit
details and ask for a private contact channel. Reports are handled on a best-effort basis; no
bug bounty is offered.

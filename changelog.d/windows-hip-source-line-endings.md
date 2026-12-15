### Fixed

- Windows checkouts keep HIP sources and headers on LF, preventing kernel precompile panics with Git's `core.autocrlf=true`. The gfx1100 guard rewrites and gfx1151/gfx1201 MoE source assemblers also handle existing CRLF copies.

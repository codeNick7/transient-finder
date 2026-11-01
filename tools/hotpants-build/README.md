# HOTPANTS — Apple Silicon build

Upstream: https://github.com/acbecker/hotpants.git (commit `63e126081509a52e96260acdcf2f77b31096c173`,
2017-02-20). No Homebrew formula exists, so this must be built from source on macOS.

## Why a patch is needed

Two portability issues block a stock build on Apple Silicon clang:

1. `malloc.h` is Linux-only — doesn't exist on macOS. Affects `main.c`, `functions.c`,
   `extractkernOnes.c`, `extractkern.c`, `maskim.c`, `alard.c`. Fixed by swapping to `stdlib.h`
   (which these files already also include separately, so this is a pure substitution).
2. The Makefile's `-pedantic-errors` flag escalates `-Wstrict-prototypes` to a hard error, which
   kills the build on the code's handful of old K&R-style no-prototype declarations (e.g.
   `void getKernelVec();`). Relaxed to `-Wno-error=strict-prototypes` only (kept `-Wall`/`-std=c99`
   as-is) rather than hand-fixing each old declaration's true signature, since several weren't
   independently verified against their real definitions.

The Makefile also needs `CFITSIOINCDIR`/`LIBDIR` pointed at Homebrew's `cfitsio`
(`/opt/homebrew/opt/cfitsio/{include,lib}`) instead of the stock relative default path.

All three changes are captured in `apple-silicon.patch`.

## Build (the pipeline expects the binary at `tools/hotpants/hotpants`)

```fish
git clone https://github.com/acbecker/hotpants.git tools/hotpants
cd tools/hotpants
git checkout 63e126081509a52e96260acdcf2f77b31096c173
git apply ../hotpants-build/apple-silicon.patch     # macOS / Apple Silicon only
brew install cfitsio                                # Linux: apt install libcfitsio-dev (and edit
make                                                #   CFITSIOINCDIR/LIBDIR in the Makefile)
./hotpants                                          # prints full usage with no args
```

Confirmed 2026-10-30: the binary is native `Mach-O 64-bit executable arm64` (not x86/Rosetta).
`tools/hotpants/` is git-ignored: it is the upstream checkout (MIT, Andy Becker), built locally.

# development shell, includes aml dependencies and dev-related helpers
{ pkgs ? import ./. { } }:
with pkgs;
mkShell.override
{
  stdenv = pkgs.clangStdenv;
}
{
  inputsFrom = [ nrmb ];
  nativeBuildInputs = [ autoreconfHook pkg-config ];
  buildInputs = [
    # deps for debug
    gdb
    # style checks
    clang-tools
    llvmPackages.openmp
  ];
}

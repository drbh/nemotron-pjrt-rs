{
  description = "Rust PJRT execution proof";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/478c8314389ef60a6286b825d8ab363ab62f73bd";
  outputs = { self, nixpkgs }: let
    pkgs = import nixpkgs { system = "x86_64-linux"; };
    native = with pkgs; [ clang protobuf pkg-config ];
  in {
    packages.x86_64-linux.default = pkgs.rustPlatform.buildRustPackage {
      pname = "nemotron-pjrt-rs";
      version = "0.1.0";
      src = pkgs.lib.cleanSource ./.;
      cargoLock = {
        lockFile = ./Cargo.lock;
        outputHashes."pjrt-0.2.0" = "sha256-uwyTgNMaF9FecEatW+lRnqkz55ZwPUzDR3Dw+KKIzaQ=";
      };
      nativeBuildInputs = native;
      LIBCLANG_PATH = "${pkgs.libclang.lib}/lib";
    };
    devShells.x86_64-linux.default = pkgs.mkShell {
      packages = native ++ (with pkgs; [ cargo rustc rustfmt clippy binutils ruff uv python312 ]);
      LIBCLANG_PATH = "${pkgs.libclang.lib}/lib";
      LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];
    };
  };
}

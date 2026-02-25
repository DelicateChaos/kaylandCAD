{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { nixpkgs, ... }:
    let
      forAllSystems = nixpkgs.lib.genAttrs [
        "aarch64-linux"
        "x86_64-linux"
      ];
    in
    {
      devShells = forAllSystems (
        system:
        let
          pkgs = import nixpkgs {
            inherit system;
            config = {
              allowUnfree = true;
              cudaSupport = true;
              cudaVersion = "12";
            };
          };
          # nvidiaPackage = pkgs.linuxPackages.nvidiaPackages.stable;
        in
        {
          default = import ./shell.nix { inherit pkgs; };
        }
      );
    };
}

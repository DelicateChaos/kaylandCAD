{ pkgs }:

let
  py = pkgs.python313.override {
    packageOverrides = self: super: {
      torch = super.torch-bin;
    };
  };
in
pkgs.mkShell {
  packages = [
    (py.withPackages (ps: [
      ps.pandas
      ps.requests
      ps.numpy
      ps.flask
      ps.pip
      ps.scipy
      ps.torch # Trying bin version
      ps.torch-geometric
      ps.opencv4
      ps.scikit-learn
      ps.matplotlib
      ps.git-filter-repo
    ]))
    pkgs.cudatoolkit
    pkgs.cudaPackages.cuda_cudart
    pkgs.cudaPackages.cudnn
    #nvidiaPackage
  ];
  shellHook = ''
    export LD_LIBRARY_PATH="/run/opengl-driver/lib:${pkgs.cudatoolkit}/lib:${pkgs.cudaPackages.cudnn}/lib:$LD_LIBRARY_PATH"
    export CUDA_PATH=${pkgs.cudatoolkit}
  '';
}

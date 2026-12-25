{
  pkgs ? import <nixpkgs> { },
}:

pkgs.mkShell {
  packages = with pkgs; [
    (texliveMedium.withPackages (
      ps: with ps; [
        orcidlink
      ]
    ))
    poppler-utils
    (python3.withPackages (
      p: with p; [
        pyscf
        qiskit
        qiskit-aer
      ]
    ))
    nixfmt
    prettier
    just
  ];
}

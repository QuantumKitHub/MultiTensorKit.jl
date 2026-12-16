# MultiTensorKit

**TensorKit extension to multifusion categories**

## Package summary
MultiTensorKit.jl provides the user a package to work with multifusion categories, the extension of regular fusion categories where the unit is no longer simple.
Multifusion categories naturally embed the structure of (bi)module categories over fusion categories.
Hence, MultiTensorKit.jl allows not only the fusion of objects within the same fusion category (as in TensorKit.jl), but also the fusion with and between module categories over these fusion categories.

MultiTensorKit.jl is built to be compatible with TensorKit, thus allowing the construction of symmetric tensors with the module structure built in.
Through this, the user can simulate quantum many-body systems with tensor networks involving module categories, which is necessary in the context of non-invertible symmetries and dualities.

## Table of contents

```@contents
Pages = ["man/fusioncats.md", "man/multifusioncats.md", "man/extension.md", "man/implementation.md", "lib/library.md", "references.md"]
Depth = 2
```

## Installation

MultiTensorKit.jl is currently not registered to the Julia General Registry.
You can install the package as
```
pkg> add https://github.com/QuantumKitHub/MultiTensorKit.jl.git
```

## Usage

As the name suggests, MultiTensorKit is an extension of [TensorKit.jl](https://github.com/QuantumKitHub/TensorKit.jl) and [TensorKitSectors.jl](https://github.com/QuantumKitHub/TensorKitSectors.jl).
Therefore, we recommend including TensorKit to your project.
Additionally, MultiTensorKit is made to be functional with [MPSKit.jl](https://github.com/QuantumKitHub/MPSKit.jl) and [MPSKitModels.jl](https://github.com/QuantumKitHub/MPSKitModels.jl) for Matrix Product State (MPS) calculations, supporting symmetries which go beyond TensorKit.
TensorKit v0.17.2 is the recommended version, and any MPSKit version from v0.3.9 onwards supports multifusion MPS.
These packages are registered in JuliaRegistries and can be added through the package manager.


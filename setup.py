from __future__ import annotations

from setuptools import find_packages, setup
from setuptools_rust import Binding, RustExtension, Strip

setup(
    packages=find_packages(),
    rust_extensions=[
        RustExtension(
            # Places the cdylib inside the Python package directory.
            # Must match: <python_package>.<lib_name>
            "daft_rotation.libdaft_rotation",
            path="Cargo.toml",
            binding=Binding.NoBinding,
            strip=Strip.All,
            cargo_manifest_args=["--locked"],
        )
    ],
)

from setuptools import find_packages, setup

setup(
    name="triton-weft",
    version="0.2.0",
    packages=find_packages(where="python", include=["triton_weft*"]),
    package_dir={"": "python"},
    include_package_data=True,
    exclude_package_data={
        "": ["__pycache__", "__pycache__/*", "*.py[cod]"],
    },
    install_requires=["weft-core>=0.2.0,<0.3"],
    entry_points={
        "triton_weft.backends": ["weft = triton_weft.backends.weft"],
    },
    python_requires=">=3.10",
    zip_safe=False,
)

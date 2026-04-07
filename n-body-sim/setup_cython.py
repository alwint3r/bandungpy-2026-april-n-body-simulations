from setuptools import Extension, setup

import numpy
from Cython.Build import cythonize


extension = Extension(
    name="nbody.sim_cython",
    sources=["src/nbody/sim_cython.pyx"],
    include_dirs=[numpy.get_include()],
    extra_compile_args=["-O3"],
)


setup(
    name="n-body-sim-cython",
    package_dir={"": "src"},
    ext_modules=cythonize([extension], language_level="3"),
)

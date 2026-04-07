from setuptools import Extension, setup

from Cython.Build import cythonize


extension = Extension(
    name="nbody_no_numpy.sim_cython",
    sources=["src/nbody_no_numpy/sim_cython.pyx"],
    # sources=["src/nbody_no_numpy/sim_pure.py"],
    extra_compile_args=["-O3"],
)


setup(
    name="n-body-sim-no-numpy-cython",
    package_dir={"": "src"},
    ext_modules=cythonize([extension], language_level="3"),
)

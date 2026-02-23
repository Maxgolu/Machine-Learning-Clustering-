from setuptools import setup, Extension

# Define the C extension for the symnmf module
symnmf_module = Extension(
    'symnmf',  # Module name to be imported in Python
    sources=['symnmfmodule.c', 'symnmf.c'],  # C source files for the extension
    include_dirs=[],  # Add any necessary include directories here
)

# Setup configuration for building the symnmf extension
setup(
    name='symnmf',
    version='1.0',
    description='Symmetric Non-negative Matrix Factorization for clustering',
    ext_modules=[symnmf_module],  # List of extensions to compile
)

#!/bin/env python3
# This file comes from setup.py of latplan-fosae, commit ea03c0f, with changes
# (https://github.com/guicho271828/latplan-fosae). latplan-fosae has no
# licence file. THIRD_PARTY.md, section 1, gives the details.

from setuptools import setup, find_packages

setup(name='latplan',
      version='0.0.1',
      # The cluster pins python/3.6.1 because that is what TF 1.15 needs.
      # A py3.7-only line fails there, for example
      # `from __future__ import annotations` or
      # `subprocess.run(capture_output=)`.
      # Declaring the range here makes an install fail loudly instead.
      python_requires='>=3.6,<3.8',
      install_requires=[
          'tensorflow-gpu==1.15.2',
          'keras==2.2.5',
          # These pins are for a bare `pip install .`. On the cluster and in
          # the conda environment, environment.yml is the authority and this
          # package is installed with --no-deps. The two files disagree on h5py
          # and protobuf, and re-resolving from here would change a working
          # environment underneath itself.
          'h5py==2.10.0',
          'numpy>=1.16.0,<1.24.0',
          'scipy==1.4.1',
          'scikit-image',
          'imageio',
          'pillow',
          'matplotlib',
          'progressbar2',
          'keras-adabound==0.6.0',
          'keras-rectified-adam==0.9.0',
          'timeout_decorator',
          'ansicolors',
          'protobuf==3.19.6',],
      packages=find_packages(),
      include_package_data=True,
)

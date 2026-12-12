# Security policy

## Report a vulnerability

Email akshay@vac.bio with "security" in the subject line. Please do not open a public
issue for a security problem.

Say which paper folder is affected, which commit, what an attacker could do, and how to
reproduce the problem.

## Supported versions

Fixes go into the `main` branch. A paper folder pins the package versions of its recorded runs.

## Files and network

The notebooks in a paper folder write figures, tables and numbers into that folder. They
read files inside it, and on Linux they read `/proc/cpuinfo` to pick a BLAS kernel. The
script in its `reproduce/` folder writes to the system's temporary folder unless given
an output path. No notebook or script makes a network request.
Installing a folder's requirements downloads packages from PyPI.

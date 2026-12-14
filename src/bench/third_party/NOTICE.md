# Third-party code

The Python files in this folder (including `evaluation/` and `linux_wrappers/`) are adapted from
biclustlib (https://github.com/padilha/biclustlib), Copyright (C) 2017 Victor Alexandre Padilha,
licensed under the GNU General Public License, version 3 or (at your option) any later version.

They were modified in 2026 for the bicluster-benchmark repository: imports were changed so the
files run outside biclustlib, the `bottleneck` dependency was removed (in `las.py` it is replaced
with `numpy.argpartition`), and the external-binary wrappers look for the QUBIC and BiMax
executables in the repository's `bin/` folder. The modified files are distributed under the same
licence (GPL-3.0-or-later); see `LICENSE` at the repository root.

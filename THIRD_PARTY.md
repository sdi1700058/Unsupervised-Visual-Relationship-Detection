# Third-party code and dependencies

This file lists the code of other people that this repository holds or uses.
For each project, it gives the source, the version, the licence, and the files
of this repository that use it.

The licence status comes from the licence files of the local copies and from
the GitHub API (`https://api.github.com/repos/<owner>/<repo>/license`). The
check took place on 22 November 2026. This file is not legal advice.

## 1. latplan-fosae: the FOSAE network

- Source: <https://github.com/guicho271828/latplan-fosae>, branch `fosae`,
  commit `ea03c0fd904bef3adbd757f2f54ef62492a1673e` (4 August 2020). This
  commit is the head of the branch `fosae` on GitHub.
- Author: Masataro Asai. The code is a new version of the First-Order State
  AutoEncoder of Asai (ICAPS 2019, <https://arxiv.org/abs/1902.08093>). It
  sits on the Latplan code base, <https://github.com/guicho271828/latplan>.
- Licence: none found. The repository has no licence file. The GitHub API
  returns "Not Found" for the licence of `guicho271828/latplan-fosae` and of
  `guicho271828/latplan`. The upstream `README.org` and `setup.py` do not name
  a licence.
- Status: no licence file. Ask the author of upstream before a public release.

### Files that come from latplan-fosae

The share is the fraction of the non-blank, non-comment lines of a file that
match one upstream file, in order (Python `difflib`). The table
lists every file with a share of 0.3 or more. The highest share of any other
file is 0.200 (`model/__init__.py`).

| File in this repository | Upstream file | Lines | Share |
|---|---|---|---|
| `model/layers.py` | `latplan/util/layers.py` | 451 | 1.000 |
| `model/loaders/image.py` | `latplan/puzzles/util.py` | 21 | 1.000 |
| `model/loaders/mnist_digits.py` | `latplan/util/mnist.py` | 16 | 1.000 |
| `model/losses.py` | `latplan/util/distances.py` | 66 | 1.000 |
| `model/losses_np.py` | `latplan/util/np_distances.py` | 22 | 1.000 |
| `model/noise.py` | `latplan/util/noise.py` | 13 | 1.000 |
| `model/plot.py` | `latplan/util/plot.py` | 53 | 1.000 |
| `model/train/stacktrace.py` | `latplan/util/stacktrace.py` | 62 | 1.000 |
| `model/loaders/base.py` | `latplan/puzzles/model/puzzle.py` | 270 | 0.993 |
| `model/model.py` | `latplan/model.py` | 2256 | 0.929 |
| `model/loaders/split_image.py` | `latplan/puzzles/split_image.py` | 8 | 0.875 |
| `model/loaders/mnist.py` | `latplan/puzzles/puzzle_mnist.py` | 23 | 0.870 |
| `model/train/hyperparameters.py` | `latplan/util/tuning.py` | 373 | 0.845 |
| `model/loaders/__init__.py` | `latplan/puzzles/__init__.py` | 11 | 0.818 |
| `environment.yml` | `environment.yml` | 19 | 0.737 |
| `model/config.py` | `config.py` | 27 | 0.593 |
| `setup.py` | `setup.py` | 23 | 0.478 |
| `model/train/strips.py` | `strips.py` | 592 | 0.404 |

"Lines" counts the non-blank, non-comment lines of the file in this
repository. The first 14 rows are copies of upstream files with few changes.
These changes adapt the network to object slots from video. Of the 14 copies,
8 have no changed line, and `model/model.py` has the most changes (195 lines
added, 36 lines removed).

`tools/datasets/setup_dataset.py` has a share of 0.086, because most of its
lines are new. Its imports, `puzzle()` and parts of `main()` come from upstream
`setup-dataset.py` (upstream lines 1-33 and 53-74), with new paths.
`setup.py`, `environment.yml` and `setup_dataset.py` give the source in their
first lines.

### Upstream Latplan at run time

The planner in `planner/ama3/` runs the upstream Latplan AMA3 tools
(`lisp/ama3-domain.bin`, `helper/ama3-problem.sh`, see
`planner/ama3/planner.py:8-11`). It reads them from the folder in
`UPSTREAM_LATPLAN`, or from a `latplan` folder beside this repository
(`planner/ama3/upstream_bridge.py:27-28`). This repository does not hold that
code.

## 2. VidVRD-helper: the official VidVRD evaluator

- Source: <https://github.com/NExTplusplus/VidVRD-helper>, commit
  `b556513ba4b1a0d46301bc1eda0546cceef2716c`. The cross-check uses
  <https://github.com/xdshang/VidVRD-helper>, commit
  `1b4de175ce6e7a103d5feaae66b68d32a306a877`.
- Author: Xindi Shang.
- Licence: MIT, in the `LICENSE` file of both repositories. The GitHub API
  gives `MIT` for both. Copyright (c) 2017-2020 Xindi Shang
  (NExTplusplus) and Copyright (c) 2017-2019 Xindi Shang (xdshang).

How this repository uses it:

- `metrics/triplet_eval.py` does not copy the evaluator. At run time, it
  imports `evaluation/video_relation_detection.py` from a clone in
  `data/deps/eval-src/NExTplusplus_VidVRD-helper/`
  (`metrics/triplet_eval.py:35-41` and `96-117`). The clone is not in git.
- The cross-check imports `evaluation/visual_relation_detection.py` from
  `data/deps/eval-src/xdshang_VidVRD-helper/` (`metrics/triplet_eval.py:42-47`).
- `metrics/m7_map.py` is a port of the evaluation code of xdshang/VidVRD-helper
  (`metrics/m7_map.py:18-23`). It has functions with the same names: `viou`,
  `voc_ap`, `eval_detection_scores`, `eval_tagging_scores` and `evaluate`. The
  text is new: 23 of its 977 non-blank, non-comment lines match
  `evaluation/visual_relation_detection.py`.
- `tests/test_m7_map.py:68-71` holds a literal copy of the `viou` loop of
  `evaluation/common.py`. 36 of the 87 non-blank, non-comment lines of
  `common.py` match.
- `relation_instances` in `metrics/triplet_eval.py:179-181` follows
  `Dataset.get_relation_insts` of `dataset/dataset.py`. It makes the same keys
  in the same order of steps. Its docstring holds the copyright notice.

The MIT licence says: "The above copyright notice and this permission notice
shall be included in all copies or substantial portions of the Software." The
licence text is in section 7.

## 3. ivtmetrics

- Source: <https://github.com/CAMMA-public/ivtmetrics>, version 0.1.5 from
  PyPI. The package metadata in `.venv-local` gives version 0.1.5, author
  Chinedu Nwoye, licence "BSD 2-clause".
- Licence: BSD 2-Clause, in the `LICENSE` file of the repository. The GitHub
  API gives `BSD-2-Clause`. Copyright (c) 2022, Research Group CAMMA.

How this repository uses it:

- `metrics/ivt_eval.py:136` imports `ivtmetrics.recognition.Recognition`.
  `metrics/ivt_eval.py:376` records the package version in the output.
- `metrics/ivt_eval.py` also holds its own numpy version of the scores and a
  copy of `Disentangle.decompose` (`metrics/ivt_eval.py:2-10`). The text is
  new: 4 of its 392 non-blank, non-comment lines match `recognition.py`, and 4
  match `disentangle.py`. The BSD notice is in section 7 as a precaution.
- `tests/test_ivt_eval.py:31-39` skips the tests that need the package when
  it is absent. `tests/test_ivt_eval.py:362` checks the version 0.1.5.
- `requirements.txt` and `environment.yml` do not list `ivtmetrics` or
  `scikit-learn`. `metrics/ivt_eval.py:16` names scikit-learn 0.24.2.

## 4. Fast Downward

- Source: <https://github.com/aibasel/downward>, tag `release-24.06.0`
  (commit `113fe1a626176f0c34888c645d4c25e7c31db372`).
- Licence: GPL-3.0, in `LICENSE.md` of the repository. The GitHub API gives
  `GPL-3.0`.
- Use: `planner/install_fd.sh:25-42` clones the tag and builds it in
  `data/deps/fast-downward/`, which is not in git.
  `planner/pddl/planner.py:196-250` finds `fast-downward.py` and runs it as a
  separate program.
- This repository holds no Fast Downward code. If a release includes Fast
  Downward or its binaries, the GPL-3.0 terms apply to that part.

## 5. Roswell

- Source: <https://github.com/roswell/roswell>. Licence: MIT (file `COPYING`,
  GitHub API `MIT`).
- Use: `planner/install_roswell.sh` installs Roswell and SBCL for the upstream
  AMA3 tools of section 1. This repository holds no Roswell code.

## 6. Python packages

`requirements.txt` lists these packages. The licences of these packages are
not part of this check.

| Package | Version | Use | Where |
|---|---|---|---|
| tensorflow-gpu | 1.15.2 | the backend of Keras | `model/model.py:23` |
| keras | 2.2.5 | the network layers and the training | `model/model.py:10-22` |
| h5py | 2.10.0 | the Keras weight files, no direct import | `requirements.txt:13` |
| numpy | 1.16 to 1.23 | arrays in all the code | `model/model.py:9` |
| scipy | 1.4.1 | least squares in the KIT 3D converter | `tools/datasets/convert_kit3d.py:86` |
| scikit-image | any | image resize | `model/model.py:1226` |
| imageio | any | image files | `model/model.py:1379` |
| pillow | any | images in the loaders | `model/loaders/labeled_objects.py:34` |
| matplotlib | any | plots | `model/config.py:8` |
| progressbar2 | any | progress bars | `model/model.py:261` |
| keras-adabound | 0.6.0 | the AdaBound optimizer | `model/train/strips.py:26` |
| keras-rectified-adam | 0.9.0 | the RAdam optimizer | `model/train/strips.py:27` |
| timeout_decorator | any | time limits in the hyperparameter search | `model/train/hyperparameters.py:2` |
| ansicolors | any | bold text in the output | `model/train/hyperparameters.py:170` |
| protobuf | 3.19.6 | a TensorFlow 1.15 dependency, no direct import | `requirements.txt:25` |

Packages that the code uses but `requirements.txt` does not list:
`ivtmetrics` 0.1.5 (section 3) and `scikit-learn` (`metrics/ivt_eval.py:16`,
`model/model.py:1668`).

## 7. Licence texts

The MIT licence of VidVRD-helper, from the NExTplusplus repository at commit
`b556513`. The text of xdshang/VidVRD-helper is the same, except for the
copyright line, "Copyright (c) 2017-2019 Xindi Shang".

```text
MIT License

Copyright (c) 2017-2020 Xindi Shang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The BSD 2-Clause licence of ivtmetrics, from the CAMMA-public repository at
commit `c0a565c`.

```text
BSD 2-Clause License

Copyright (c) 2022, Research Group CAMMA
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

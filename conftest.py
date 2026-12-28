# SPDX-License-Identifier: Apache-2.0
# Scratch-repo fixtures must not see a caller-exported git repo
# (GIT_DIR, GIT_COMMON_DIR, ...) or they rewrite its config (HIPF-1792). Runs
# before test modules import, so modules that copy os.environ see the clean env.
import os
import subprocess

for _var in subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True).split():
    os.environ.pop(_var, None)

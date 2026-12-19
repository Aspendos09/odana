"""Stages only the hunks of `git diff FILE` that contain MARKER (other
sessions' hunks in the same file stay unstaged). Usage:
python scratch/stage_hunk.py FILE MARKER"""

import subprocess
import sys

path, marker = sys.argv[1], sys.argv[2]
diff = subprocess.run(["git", "diff", "-U3", path], capture_output=True, text=True,
                      check=True).stdout
head, *hunks = diff.split("\n@@")
keep = [h for h in hunks if marker in h]
if not keep:
    sys.exit("no hunk contains the marker")
patch = head + "".join("\n@@" + h for h in keep)
if not patch.endswith("\n"):
    patch += "\n"
subprocess.run(["git", "apply", "--cached", "--recount", "-"], input=patch, text=True,
               check=True)
print(f"staged {len(keep)} of {len(hunks)} hunks")

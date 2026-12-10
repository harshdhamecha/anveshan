"""Stage 1: decoding, motion, detection + tracking, windowing and the window gate."""

import os

# Ultralytics pip-installs missing packages at runtime by default, which bypasses uv.lock.
# Turn that off (it reads this once, at import) so a missing dependency fails loudly instead.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

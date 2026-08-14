"""Launch the eval harness from python (bypasses the MSYS-background node death)."""
import subprocess
import sys

NODE = r"C:/Program Files/nodejs/node.exe"
r = subprocess.run(
    [NODE, "eval/run_protocol.mjs",
     "--dir", "H:/poidh323-data/raw_images",
     "--manifest", "eval/webproxy-manifest.json",
     "--batch-size", "150"],
    cwd=r"G:/poidh-ai-image-detector",
    stdin=subprocess.DEVNULL,
)
sys.exit(r.returncode)

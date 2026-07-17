# Run this in a NEW Colab cell, after the main pipeline script has finished
# running (so sh_dip_results/tables and sh_dip_results/figures already have
# content to zip up).

import os
import shutil
from google.colab import files

# Uses OUTPUT_DIR if it's already defined in this session (it is, once the
# pipeline script has run), otherwise falls back to the known folder name.
try:
    results_dir = OUTPUT_DIR
except NameError:
    results_dir = "sh_dip_results"

if not os.path.isdir(results_dir):
    raise FileNotFoundError(
        f"'{results_dir}' not found in this session. Run the main pipeline "
        f"script first so there are tables/figures to download."
    )

table_files = os.listdir(f"{results_dir}/tables") if os.path.isdir(f"{results_dir}/tables") else []
figure_files = os.listdir(f"{results_dir}/figures") if os.path.isdir(f"{results_dir}/figures") else []
print(f"Found {len(table_files)} table(s) and {len(figure_files)} figure(s) in '{results_dir}/'")

# Zip the whole results folder (tables/ and figures/ subfolders included,
# structure preserved) into ONE archive -- much more reliable in Colab than
# calling files.download() once per file, which gets throttled/blocked when
# there are more than a handful.
zip_path = shutil.make_archive("sh_dip_all_results", "zip", results_dir)
print(f"Zipped to: {zip_path}  ({os.path.getsize(zip_path) / 1024:.1f} KB)")

# Trigger a single browser download of the zip.
files.download(zip_path)

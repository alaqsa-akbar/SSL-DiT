from hamer.models import download_models
from hamer.configs import CACHE_DIR_HAMER
print(f"Downloading HAMER models to {CACHE_DIR_HAMER} ...")
download_models(CACHE_DIR_HAMER)
print("Done.")

"""Downloads a sample of public replays from Hugging Face.

  python get_replays.py --char FOX --count 1000
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

from huggingface_hub import HfApi, hf_hub_download

REPO = "erickfm/slippi-public-dataset-v3.7"
BAD_CHARS = set('<>:"\\|?*')  # not allowed in Windows file names


def fetch(path, out):
    try:
        hf_hub_download(REPO, path, repo_type="dataset", local_dir=out)
    except Exception as e:
        return f"{path}: {e}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", default="FOX", help="character folder name on the dataset page")
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--out", default="replays")
    args = ap.parse_args()

    tree = HfApi().list_repo_tree(REPO, args.char.upper(), recursive=True, repo_type="dataset")
    picked = list(islice((f for f in tree if f.path.endswith(".slp") and not BAD_CHARS & set(f.path)), args.count))
    print(f"{len(picked)} replays, {sum(f.size for f in picked) / 1e9:.1f} GB")
    if input("Download? [y/n] ").strip().lower() == "y":
        with ThreadPoolExecutor(8) as pool:
            failed = [e for e in pool.map(lambda f: fetch(f.path, args.out), picked) if e]
        for e in failed[:5]:
            print(f"  failed {e}")
        print(f"{len(picked) - len(failed)} of {len(picked)} replays are in {args.out}")
        print(f"Done. Next: python melee_predict.py extract {args.out} --events public.csv")

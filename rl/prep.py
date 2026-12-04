"""Cache the training lines' leave-one-out priors (computed from training lines only) in data/.
Run once before parallel training runs. Usage: python -m rl.prep"""
import time, warnings
warnings.filterwarnings("ignore")

from pilot.env import Data
from rl.common import DATA, SPLIT, eligible, load_json, train_data

if __name__ == "__main__":
    t = time.time()
    split = load_json(SPLIT)
    td = train_data(Data(DATA), split["train"])
    n_ok = sum(eligible(td, i) for i in range(len(td.ccle_name)))
    print(f"training priors for {len(td.ccle_name)} lines ({n_ok} with 384 usable drugs) in {time.time() - t:.0f} s")

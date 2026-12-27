import csv, json, os, re
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel
from gensim.models.phrases import Phrases
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

KS = [5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]
SEEDS = [1, 2, 3, 4, 5]
PASSES, NO_BELOW, NO_ABOVE, TOPN = 10, 20, 0.4, 20
OUT = "topic_runs.jsonl"
STOP = set(ENGLISH_STOP_WORDS) | set("""invention utility model method methods system systems device devices
apparatus said wherein comprises comprising comprise provided provides providing include includes including
disclosed discloses present embodiment embodiments according plurality based used using use thereof therein
following steps step disclosure relates relating arranged connected""".split())

def load_texts():
    texts = []
    with open("families.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["title"] and d["abstract"]:
                toks = re.findall(r"[a-z]{3,}", (d["title"] + " " + d["abstract"]).lower())
                texts.append([t for t in toks if t not in STOP])
    phrases = Phrases(texts, min_count=NO_BELOW, threshold=10)
    return [phrases[t] for t in texts]

def init():
    global TEXTS, DIC, CORPUS
    TEXTS = load_texts()
    DIC = Dictionary(TEXTS)
    DIC.filter_extremes(no_below=NO_BELOW, no_above=NO_ABOVE, keep_n=20000)
    CORPUS = [DIC.doc2bow(t) for t in TEXTS]

def fit(job):
    k, seed = job
    m = LdaModel(CORPUS, num_topics=k, id2word=DIC, passes=PASSES, chunksize=2000,
                 alpha="auto", eta="auto", random_state=seed, eval_every=None)
    words = [[w for w, _ in m.show_topic(i, TOPN)] for i in range(k)]
    cv = CoherenceModel(topics=words, texts=TEXTS, dictionary=DIC, coherence="c_v",
                        processes=1).get_coherence()
    return {"k": k, "seed": seed, "c_v": float(cv), "topics": words}

def stability(a, b):
    s = np.array([[len(set(x) & set(y)) / len(set(x) | set(y)) for y in b] for x in a])
    r, c = linear_sum_assignment(-s)
    return s[r, c].mean()

def main():
    done = []
    if os.path.exists(OUT):
        with open(OUT) as f:
            done = [json.loads(l) for l in f]
    have = {(d["k"], d["seed"]) for d in done}
    jobs = [(k, s) for k in KS for s in SEEDS if (k, s) not in have]
    workers = max(1, min(6, (os.cpu_count() or 2) - 2))
    print(f"runs to do: {len(jobs)} | workers: {workers}", flush=True)
    with ProcessPoolExecutor(workers, initializer=init) as ex, open(OUT, "a") as f:
        for i, fut in enumerate(as_completed([ex.submit(fit, j) for j in jobs]), 1):
            d = fut.result()
            done.append(d)
            f.write(json.dumps(d) + "\n")
            f.flush()
            print(f"[{i}/{len(jobs)}] k={d['k']} seed={d['seed']} c_v={d['c_v']:.4f}", flush=True)
    with open("topic_k.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "c_v_mean", "c_v_sd", "stability"])
        print("\n k  c_v_mean  c_v_sd  stability")
        for k in KS:
            g = [d for d in done if d["k"] == k]
            cv = [d["c_v"] for d in g]
            st = np.mean([stability(a["topics"], b["topics"]) for a, b in combinations(g, 2)])
            w.writerow([k, np.mean(cv), np.std(cv, ddof=1), st])
            print(f"{k:2d}  {np.mean(cv):.4f}   {np.std(cv, ddof=1):.4f}  {st:.3f}")

if __name__ == "__main__":
    main()

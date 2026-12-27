import csv, json, sys
from collections import Counter, defaultdict
import numpy as np
import topic_k as tk

K = int(sys.argv[1]) if len(sys.argv) > 1 else 12

def main():
    runs = [d for d in map(json.loads, open(tk.OUT)) if d["k"] == K]
    score = {a["seed"]: np.mean([tk.stability(a["topics"], b["topics"]) for b in runs if b is not a]) for a in runs}
    seed = max(sorted(score), key=score.get)
    print(f"k={K} representative seed={seed} (mean similarity {score[seed]:.3f})", flush=True)

    tk.init()
    m = tk.LdaModel(tk.CORPUS, num_topics=K, id2word=tk.DIC, passes=tk.PASSES, chunksize=2000,
                    alpha="auto", eta="auto", random_state=seed, eval_every=None)
    words = [[w for w, _ in m.show_topic(i, tk.TOPN)] for i in range(K)]
    saved = next(d for d in runs if d["seed"] == seed)["topics"]
    print("reproduces saved run:", words == saved)
    m.save(f"lda_k{K}.model")

    fams = [d for d in map(json.loads, open("families.jsonl", encoding="utf-8")) if d["title"] and d["abstract"]]
    docs = defaultdict(list)
    with open(f"doc_topics_k{K}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family_id", "topic", "prob"])
        for d, bow in zip(fams, tk.CORPUS):
            t, p = max(m.get_document_topics(bow, minimum_probability=0), key=lambda x: x[1])
            w.writerow([d["family_id"], t + 1, f"{p:.4f}"])
            docs[t].append((float(p), d))

    with open(f"topics_k{K}.txt", "w", encoding="utf-8") as out:
        for t in range(K):
            g = sorted(docs[t], key=lambda x: (-x[0], x[1]["family_id"]))
            ipc = Counter(c for _, d in g for c in {s[:4] for s in d["ipc"]})
            lines = [f"\n=== T{t+1} | n={len(g)} | share={len(g)/len(fams):.1%}",
                     "words: " + ", ".join(words[t]),
                     "IPC: " + ", ".join(f"{c} {v/max(1,len(g)):.0%}" for c, v in ipc.most_common(5))]
            lines += [f"  - [{d['family_id']}] {d['title']}" for _, d in g[:8]]
            text = "\n".join(lines)
            print(text)
            out.write(text + "\n")

if __name__ == "__main__":
    main()

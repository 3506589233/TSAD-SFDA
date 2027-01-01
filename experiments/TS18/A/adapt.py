from base9 import read, write, sha
from pathlib import Path
import subprocess, sys, time, os, torch, numpy as np
import engine as e, run5, recovery

plan = read("plan.json")
workflow = read("workflow.json")
configs = plan["configs"]
matrix = plan["matrix"]
groups = plan["groups"]
units = plan["units"]
main = matrix["A0"]
matches = [g for g in matrix["NH"] if g.startswith("Match")]
e.proto = read("bundle/protocol.json")
e.proto["targets"] = read("workflow.json")["targets_meta"]


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def model_path(a, s):
    return Path("bundle/cloud_data/s1") / f"seed{s}_state_dict.pt"


class Unit(e.Context):
    def __init__(self, a, m, s):
        if a != plan["selected_source"]:
            raise ValueError("source is not the locked selected source: " + str(a))
        if m not in plan["targets"]:
            raise ValueError("target is not in locked target list: " + str(m))
        self.s = s
        self.key = f"{a}/{m}/seed{s}"
        ent = e.proto["s1"][str(s)]
        fp = model_path(a, s)
        if sha(fp) != ent["state_dict_sha256"]:
            raise ValueError("source weight hash mismatch: " + str(fp))
        sd = run5.load_s1_state("bundle", e.proto, s)
        self.src = run5.make_s1_model(e.proto, sd, e.device)
        self.x = torch.from_numpy(run5.load_target_windows("bundle", e.proto, m)).to(e.device)
        self.n = len(self.x)
        self.a = {}
        self.st = dict(batch=recovery.make_batch_index_stream(s, 500, 128, self.n))
        t = run5.P.build_sampling(self.n, m, s, e.proto)
        self.ref = t["alignment_ref_idx"].astype(np.int64)
        self.u = t["alignment_orig_idx"].astype(np.int64)
        self.a["ref"] = e.tensor(self.ref)
        weights = Path("weights") / a / f"{s}.pt"
        self.source_weight_sha = sha(weights)
        if self.source_weight_sha != ent["state_dict_sha256"]:
            raise ValueError("weights copy differs from protocol state file")
        self.identity = dict(route=self.key, source=self.source_weight_sha,
                             target=e.proto["targets"][m]["sha256"], plan=sha("plan.json"))

    def finish(self, g, net, c, out, bank, flat, values, updates, t, first, diag, enc):
        assert updates == 500 and torch.isfinite(torch.stack(values)).all()
        assert bank._last_k == max(1, int((self.n if g == "NH" else 128) * .1))
        self.z = self.features(self.full(net, c))

    def rec(self, g, d):
        if g == "A0":
            return recovery.recover(self.src, self.x, np.arange(self.n, dtype=np.int64), self.s, d / "a0")
        self.run(g, configs[g], d)
        return self.z

    def fit(self, z, idx):
        self.a["target"] = e.tensor(idx)
        return self.fixed(z, dict(align="MMD", entropy=0))


def get_pool(c, m, s):
    sys.path.insert(0, "selectors")
    import pool17
    logits, z = run5.infer_full_windows(c.src, c.x, e.device, 512)
    p = run5.probability_from_logits(logits)
    pools, flows = pool17.build(m, s, c.src, c.x, p, z)
    return pools, flows, p


def process(i):
    start = time.time()
    u = units[i]
    a, m, seed = u.split("/")
    s = int(seed[4:])
    d = Path("result") / u
    d.mkdir(parents=True, exist_ok=True)
    c = Unit(a, m, s)

    def event(g):
        print(i, u, g, round(time.time() - start), flush=True)

    if (d / "state.json").exists():
        assert read(d / "state.json") == c.identity
    else:
        write(d / "state.json", c.identity)
    if (d / "done.json").exists():
        for f, h in read(d / "done.json")["files"].items():
            assert sha(d / f) == h
        return
    work = Path("work") / u
    work.mkdir(parents=True, exist_ok=True)
    idx = d / "index.npz"
    scores = {}
    if idx.exists():
        v = np.load(idx)
        assert np.array_equal(c.ref, v["ref"]), "index ref mismatch"
        pools = {k[2:]: v[k] for k in v if k.startswith("p_")}
        flows = {k[2:]: v[k] for k in v if k.startswith("f_")}
        scores["Frozen"] = v["Frozen"]
    else:
        pools, flows, scores["Frozen"] = get_pool(c, m, s)
    assert np.array_equal(c.u, flows["UU"])
    K = len(pools["TP"]) - len(pools["L"])
    assert K >= 0
    for g in main + matches:
        j = pools[g]
        assert len(j) > 0 and np.all(np.diff(j) > 0) and j.min() >= 0 and j.max() < c.n
        assert flows[g].shape == (200, 128) and np.isin(flows[g], j).all()
        if g in main[3:] + matches:
            inc = np.setdiff1d(j, pools["L"])
            assert len(inc) == K and np.isin(inc, pools["Q"]).all() and len(j) == len(pools["TP"])
    if not idx.exists():
        atomic_npz(d / "index.npz", ref=c.ref,
                   **{"p_" + g: pools[g] for g in main + matches + ["L", "Q"]},
                   **{"f_" + g: flows[g] for g in main + matches},
                   Frozen=scores["Frozen"])
    event("pools")
    digests = {}
    for r, gs in matrix.items():
        ref = work / (r + ".npy")
        if ref.exists():
            z = torch.from_numpy(np.load(ref)).to(e.device)
        else:
            z = c.rec(r, work)
            np.save(work / "temp.npy", z.cpu().numpy())
            os.replace(work / "temp.npy", ref)
        assert z.shape == (c.n, c.src.classifier.in_features) and torch.isfinite(z).all()
        digests[r] = sha(ref)
        event(r)
        for g in gs:
            name = r + "_" + g
            f = work / (name + ".npy")
            if not f.exists():
                np.save(work / "tmp.npy", c.fit(z, flows[g]))
                os.replace(work / "tmp.npy", f)
            arr = np.load(f)
            assert arr.shape == (c.n,) and np.isfinite(arr).all() and arr.min() >= 0 and arr.max() <= 1
            scores[name] = arr
        event("aligned " + r)
    assert set(scores) == set(groups), (sorted(scores), groups)
    assert all(x.shape == (c.n,) and np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 for x in scores.values())
    atomic_npz(d / "scores.npz", **scores)
    files = {f.name: sha(f) for f in sorted(d.iterdir()) if f.is_file() and f.name != "done.json"}
    tmp = d / "tmp.json"
    write(tmp, dict(files=files, k=K, refs=digests, time=time.time() - start))
    os.replace(tmp, d / "done.json")
    event("done")


if __name__ == "__main__":
    for i in sys.argv[1:]:
        process(int(i))

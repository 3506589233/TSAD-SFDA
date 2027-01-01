"""Automatic prefetch: materialize only the locked index ahead of alignment.

No labels are read. The same locked get_pool() is used; publication is atomic
via a temporary directory/file so adapt.py can consume index.npz safely.
"""
from adapt import *
import shutil


def one(i):
    u = units[i]
    a, m, s0 = u.split("/")
    s = int(s0[4:])
    d = Path("result") / u
    if (d / "index.npz").exists() or (d / "done.json").exists():
        return False
    tmp = Path("prefetch") / str(i)
    tmp.mkdir(parents=True, exist_ok=True)
    for stale in ("index.npz.tmp", "state.json.tmp"):
        p = tmp / stale
        if p.exists():
            p.unlink()
    c = Unit(a, m, s)
    pools, flows, p = get_pool(c, m, s)
    assert np.array_equal(c.u, flows["UU"])
    write(tmp / "state.json", c.identity)
    atomic_npz(tmp / "index.npz", ref=c.ref,
               **{"p_" + g: pools[g] for g in main + matches + ["L", "Q"]},
               **{"f_" + g: flows[g] for g in main + matches},
               Frozen=p)
    d.parent.mkdir(parents=True, exist_ok=True)
    if not d.exists():
        try:
            os.rename(tmp, d)
            print("index", i, time.strftime("%H:%M:%S"), flush=True)
            return True
        except OSError:
            pass
    if (d / "done.json").exists() or (d / "index.npz").exists():
        shutil.rmtree(tmp, ignore_errors=True)
        return False
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "state.json").exists():
        os.replace(tmp / "state.json", d / "state.json")
    # index.npz is the readiness marker consumed by adapt.py
    os.replace(tmp / "index.npz", d / "index.npz")
    shutil.rmtree(tmp, ignore_errors=True)
    print("index", i, time.strftime("%H:%M:%S"), flush=True)
    return True


if __name__ == "__main__":
    for f, h in plan["code"].items():
        assert sha(f) == h, f
    if len(sys.argv) > 1:
        for a in sys.argv[1:]:
            one(int(a))
    else:
        for i in range(len(units)):
            if not (Path("result") / units[i] / "done.json").exists():
                one(i)

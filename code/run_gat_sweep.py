"""GAT sweep for the methodology audit — GPU-ready, sharded for a Slurm array.

Each job = (config, split). Shard k of K runs jobs i with i % K == k, writes one JSON per job and
skips jobs whose JSON already exists, so a timed-out array task can simply be resubmitted.

Every run: global RNG seeded; node-level split (seed = split, identical to fast_methods.py, so
GAT and label propagation are compared on the same held-out genes); best checkpoint by validation
AUPRC with early stopping; evaluated test-vs-test and test-vs-train.

    python run_gat_sweep.py --list                     # print the job table
    python run_gat_sweep.py --shard 0 --nshards 4      # one array task
    python run_gat_sweep.py --only "A6 early L3" --splits 1 --max_steps 30   # quick check
"""
from __future__ import annotations
import os, sys, json, time, argparse, platform
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from harness import (Data, ALL6, E5, SHORT, GROUPS, NONCUR, XALL, NEW_TYPES, GROUPS_V5, NONCUR_C, seed_all, node_split, evaluate,  # noqa: E402
                     degree_preserving_shuffle, comember_matrix, within_pairs, val_auprc)
from gat2 import Net  # noqa: E402
from gat3 import Net3, norm_adj, correct_and_smooth, pair_from_probs  # noqa: E402


def J(name, types, arch="early", layers=3, gate="softmax", inp="random", view="typed", labels="all"):
    return dict(name=name, types=list(types), arch=arch, layers=layers, gate=gate, input=inp,
                view=view, labels=labels)


def configs():
    c = []
    # ---- Q1 which source predicts best: each alone, combined, and leave-one-out
    c += [J("single " + SHORT[t], [t]) for t in ALL6]
    c += [J("E5 early L3", E5), J("A6 early L3", ALL6)]
    c += [J("A6 minus " + SHORT[t], [x for x in ALL6 if x != t]) for t in ALL6]
    # ---- controls
    c += [J("A6 shuffled", ALL6, view="shuffled"), J("E5 shuffled", E5, view="shuffled"),
          J("measured feats, no edges", [], inp="measured", view="none")]
    # ---- Q2 higher-order reasoning across sources: early vs late fusion at depth 1, 2, 3
    #      (depth 1 cannot use cross-source paths, so the depth-3 gap minus the depth-1 gap
    #       isolates multi-hop cross-source reasoning from architectural differences)
    for nm, ts in (("A6", ALL6), ("E5", E5)):
        for L in (1, 2, 3):
            if L != 3:                                    # early L3 is already defined above
                c.append(J("%s early L%d" % (nm, L), ts, layers=L))
            c.append(J("%s late L%d" % (nm, L), ts, arch="late", layers=L))
    c += [J("A6 untyped", ALL6, view="untyped")]          # does knowing the edge type help at all
    # ---- Q3 alternatives that might do better, each change isolated and then combined
    c += [J("A6 sigmoid gate", ALL6, gate="sigmoid"),
          J("A6 signed+bidir", ALL6, view="signed_bidir"),
          J("A6 signed+bidir+sigmoid", ALL6, gate="sigmoid", view="signed_bidir"),
          J("A6 label-trick", ALL6, inp="random+labels"),
          J("A6 label-trick+signed+bidir+sigmoid", ALL6, inp="random+labels", gate="sigmoid", view="signed_bidir"),
          J("A6 measured feats", ALL6, inp="measured"),
          J("A6 measured+random", ALL6, inp="random+measured")]
    # ---- robustness to the label set: metabolic KEGG maps only
    c += [J(n + " [metabolic]", ts, **kw) for n, ts, kw in (
        ("A6 early L3", ALL6, {}), ("E5 early L3", E5, {}), ("A6 late L3", ALL6, {"arch": "late"}),
        ("A6 label-trick", ALL6, {"inp": "random+labels"}), ("A6 shuffled", ALL6, {"view": "shuffled"}))]
    for x in c:
        if "[metabolic]" in x["name"]:
            x["labels"] = "metabolic"
    names = [x["name"] for x in c]
    assert len(names) == len(set(names)), "duplicate config names"
    return c


def J3(name, types, layers=3, arch="early", attn="v2", count=True, residual=True, appnp=0, head="pair",
       ko="norm", view="signed_bidir", gate="sigmoid", inp="random", labels="all"):
    """revised architecture (gat3.Net3). Defaults = the full set of fixes; each config switches one off."""
    return dict(name=name, types=list(types), arch=arch, layers=layers, gate=gate, input=inp, view=view,
                labels=labels, v3=True, attn=attn, count=count, residual=residual, appnp=appnp, head=head, ko=ko)


def configs_v3():
    c = []
    # ---- step-by-step from the original A6 early L3 (v1, no count, no residual, typed, softmax gates)
    c += [J3("v3 A6 base v1", ALL6, attn="v1", count=False, residual=False, ko="edge", view="typed", gate="softmax"),
          J3("v3 A6 +v2", ALL6, count=False, residual=False, ko="edge", view="typed", gate="softmax"),
          J3("v3 A6 +v2+count", ALL6, residual=False, ko="edge", view="typed", gate="softmax"),
          J3("v3 A6 +v2+count+signed", ALL6, residual=False, ko="edge", gate="sigmoid"),
          J3("v3 A6 +v2+count+signed+konorm", ALL6, residual=False, ko="norm"),
          J3("v3 A6 +v2+count+signed+kosig", ALL6, residual=False, ko="sig")]
    # ---- depth: residual at 3/4/6, non-residual at 6, output propagation
    c += [J3("v3 A6 full res L%d" % L, ALL6, layers=L) for L in (3, 4, 6)]
    c += [J3("v3 A6 full nores L6", ALL6, layers=6, residual=False),
          J3("v3 A6 full res L3 appnp10", ALL6, appnp=10)]
    # ---- labels at prediction time: per-gene head (+ Correct & Smooth, reported alongside)
    c += [J3("v3 A6 full res L3 node", ALL6, head="node"),
          J3("v3 E5 full res L3", E5), J3("v3 E5 full res L3 node", E5, head="node")]
    # ---- fusion test re-done with the revised layers (early L3 = 'full res L3' above)
    for nm, ts in (("A6", ALL6), ("E5", E5)):
        for arch, L in (("early", 1), ("late", 1), ("late", 3)):
            c.append(J3("v3 %s full %s L%d" % (nm, arch, L), ts, layers=L, arch=arch))
    # ---- controls: degree-preserving shuffle (knockout as edges, so no unshuffled signature leaks in)
    c += [J3("v3 A6 full res L3 shuffled", ALL6, view="shuffled"),
          J3("v3 E5 full res L3 shuffled", E5, view="shuffled"),
          J3("v3 A6 full res L3 node shuffled", ALL6, view="shuffled", head="node")]
    names = [x["name"] for x in c]
    assert len(names) == len(set(names)), "duplicate config names"
    return c


def configs_v4():
    """data/ecoli_v2 with the new evidence layers. Architecture = best of round 2:
    GATv2 + count channel + signed/bidirectional + per-knockout normalisation, no residual, 3 layers."""
    B = dict(residual=False)
    c = [J3("v4 %s" % g, ts, **B) for g, ts in GROUPS.items()]                                  # groups
    c += [J3("v4 E5+%s" % SHORT[t], list(GROUPS["E5"]) + [t], **B) for t in NEW_TYPES]           # add one to E5
    c += [J3("v4 NONCUR-minus:%s" % SHORT[t], [x for x in NONCUR if x != t], **B) for t in NONCUR]  # leave one out
    c += [J3("v4 %s node" % g, GROUPS[g], head="node", **B) for g in ("MEAS", "NONCUR", "XALL", "ALLV2")]
    c += [J3("v4 NONCUR %s L%d" % (arch, L), NONCUR, arch=arch, layers=L, **B)                    # fusion test
          for arch, L in (("early", 1), ("late", 1), ("late", 3))]
    c += [J3("v4 %s shuffled" % g, GROUPS[g], view="shuffled", **B) for g in ("NONCUR", "XALL")]
    names = [x["name"] for x in c]
    assert len(names) == len(set(names)), "duplicate config names"
    return c


def configs_v5():
    """data/ecoli_v3, round 4: cleaned groups, co-fitness variants and the co-occurrence check, each on
    KEGG labels and on GO-BP (experimental evidence) labels. Same architecture as v4."""
    B = dict(residual=False)
    c = []
    for lab, tag in (("all", "kegg"), ("go", "go")):
        c += [J3("v5 %s %s" % (tag, g), ts, labels=lab, **B) for g, ts in GROUPS_V5.items()]
        c.append(J3("v5 %s NONCUR_C shuffled" % tag, NONCUR_C, view="shuffled", labels=lab, **B))
    names = [x["name"] for x in c]
    assert len(names) == len(set(names)), "duplicate config names"
    return c


def configs_v6():
    """data/ecoli_v3, round 5: ablations of the final model (XALL_C, 12 layers). Each config removes or
    changes one thing relative to the full model. KEGG: leave one layer out, architecture components,
    depth/propagation, fusion, head, untyped edges. GO: leave one layer out."""
    B = dict(residual=False)
    X = GROUPS_V5["XALL_C"]
    c = []
    for lab, tag in (("all", "kegg"), ("go", "go")):
        c.append(J3("v6 %s full" % tag, X, labels=lab, **B))
        c += [J3("v6 %s minus:%s" % (tag, SHORT[t]), [x for x in X if x != t], labels=lab, **B) for t in X]
    L = dict(labels="all", **B)
    c += [J3("v6 kegg comp:static_attention", X, attn="v1", **L),
          J3("v6 kegg comp:no_sum_channel", X, count=False, **L),
          J3("v6 kegg comp:unsigned_oneway", X, view="typed", **L),
          J3("v6 kegg comp:ko_unnormalised", X, ko="edge", **L),
          J3("v6 kegg comp:ko_as_features", X, ko="sig", **L),
          J3("v6 kegg comp:softmax_gates", X, gate="softmax", **L),
          J3("v6 kegg depth:L2", X, layers=2, **L),
          J3("v6 kegg depth:L4", X, layers=4, **L),
          J3("v6 kegg depth:res_L3", X, labels="all", residual=True),
          J3("v6 kegg depth:res_L6", X, labels="all", residual=True, layers=6),
          J3("v6 kegg depth:appnp10", X, appnp=10, **L),
          J3("v6 kegg fusion:early_L1", X, layers=1, **L),
          J3("v6 kegg fusion:late_L1", X, arch="late", layers=1, **L),
          J3("v6 kegg fusion:late_L3", X, arch="late", **L),
          J3("v6 kegg head:node", X, head="node", **L),
          J3("v6 kegg edges:untyped", X, view="untyped", **L)]
    names = [x["name"] for x in c]
    assert len(names) == len(set(names)), "duplicate config names"
    return c


def job_list(splits, suite="audit"):
    cfgs = {"audit": configs, "v3": configs_v3, "v4": configs_v4, "v5": configs_v5, "v6": configs_v6}[suite]()
    return [{**cfg, "split": s} for s in splits for cfg in cfgs]   # split-major: early splits finish first


def fname(out, j):
    safe = "".join(ch if ch.isalnum() else "_" for ch in j["name"])
    return os.path.join(out, "%s__s%d.json" % (safe, j["split"]))


_DATA = {}
def get_data(labels):
    if labels not in _DATA:
        _DATA[labels] = Data(labels)
    return _DATA[labels]


def edges_for(data, j, dev):
    v = j["view"]
    if v == "typed":
        e = data.view(j["types"])
    elif v == "shuffled":
        e = degree_preserving_shuffle(data, j["types"], seed=500 + j["split"])   # same shuffle as fast_methods
    elif v == "untyped":
        e = data.untyped(j["types"])
    elif v == "signed_bidir":
        e = data.view(j["types"], signed_bidir=True)
    elif v == "none":
        e = {"_none": (np.zeros((2, 0), np.int64), np.zeros(0, np.float32))}
    else:
        raise ValueError(v)
    if j.get("v3"):
        if j["ko"] == "norm":
            e = data.ko_normalise(e)
        elif j["ko"] == "sig":                     # knockout becomes node features, not edges
            e = {t: v for t, v in e.items() if t != "perturbation_affects" and not t.startswith("knockout_")}
    return {t: (torch.tensor(ei, dtype=torch.long, device=dev), torch.tensor(w, dtype=torch.float32, device=dev))
            for t, (ei, w) in e.items()}


def run(j, dev, max_steps=600, eval_every=15, patience=10, batch=20000, lr=3e-3):
    t0 = time.time()
    seed_all(j["split"])
    data = get_data(j["labels"])
    split = node_split(data, j["split"])
    E = edges_for(data, j, dev)
    P = {p: i for i, p in enumerate(data.paths)}
    Y = np.zeros((data.n, len(P)), np.float32)
    for g in split["train"]:
        for p in data.gene_paths[int(g)]:
            Y[int(g), P[p]] = 1.0
    Yt = torch.tensor(Y, device=dev)
    held = torch.tensor(np.concatenate([split["val"], split["test"]]), device=dev)
    assert Yt[held].abs().sum() == 0, "held-out labels must never enter the input"

    if j.get("v3"):
        sig = data.ko_signature() if (j["ko"] == "sig" and "perturbation_affects" in j["types"]) else None
        model = Net3(list(E), data.n, len(P), arch=j["arch"], input_mode=j["input"], X_extra=sig,
                     layers=j["layers"], gate=j["gate"], attn=j["attn"], count=j["count"],
                     residual=j["residual"], appnp=j["appnp"], head=j["head"], seed=j["split"]).to(dev)
    else:
        model = Net(j["arch"], list(E), data.n, input_mode=j["input"], X_measured=data.X_measured,
                    n_paths=len(P), layers=j["layers"], gate=j["gate"], seed=j["split"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    label_trick = "labels" in j["input"]
    node_head = j.get("head") == "node"
    tr_idx = torch.tensor(split["train"], dtype=torch.long, device=dev)

    rng = np.random.default_rng(j["split"])
    tr = split["train"]
    pr = within_pairs(tr)
    y = comember_matrix(data, tr, tr)[np.triu_indices(len(tr), 1)]
    pos, neg = pr[y], pr[~y]
    neg = neg[rng.choice(len(neg), min(len(neg), 3 * len(pos)), replace=False)]
    pool = torch.tensor(np.concatenate([pos, neg]), dtype=torch.long, device=dev)
    lab = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))]).to(dev)

    def scorer(h):
        def f(pairs):
            out = []
            with torch.no_grad():
                for i in range(0, len(pairs), 500000):
                    pt = torch.tensor(pairs[i:i + 500000], dtype=torch.long, device=dev)
                    out.append(model.pair_logits(h, pt).float().cpu().numpy())
            return np.concatenate(out) if out else np.array([])
        return f

    def embed_eval():
        model.eval()
        with torch.no_grad():
            return model.embed(E, Yt if label_trick else None)

    best, best_state, best_step, bad, step = -1.0, None, 0, 0, 0
    hist = {"loss": [], "val_step": [], "val_auprc": []}   # training curve: loss every step, val AUPRC every eval
    for step in range(1, max_steps + 1):
        model.train()
        if label_trick:
            # half the training genes show their labels, the other half are targets; a pair is used
            # only if at least one endpoint is hidden (hidden-hidden mirrors test-test, hidden-visible
            # mirrors test-train)
            perm = torch.randperm(len(tr), device=dev)
            tr_t = torch.tensor(tr, device=dev)
            vis = torch.zeros(data.n, dtype=torch.bool, device=dev); vis[tr_t[perm[:len(tr) // 2]]] = True
            Lm = Yt * vis[:, None].float()
            ok = (~vis[pool[:, 0]] | ~vis[pool[:, 1]]).nonzero().squeeze(1)
            idx = ok[torch.randperm(len(ok), device=dev)[:batch]]
            h = model.embed(E, Lm)
        else:
            idx = torch.randperm(len(pool), device=dev)[:batch]
            h = model.embed(E)
        if node_head:   # per-gene multi-label pathway loss on training genes only
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model.node_logits(h)[tr_idx], Yt[tr_idx])
        else:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model.pair_logits(h, pool[idx]), lab[idx])
        hist["loss"].append(round(float(loss.detach()), 5))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % eval_every == 0:
            v = val_auprc(scorer(embed_eval()), data, split)
            hist["val_step"].append(step); hist["val_auprc"].append(round(float(v), 5))
            if v > best:
                best, best_step, bad = v, step, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    h_best = embed_eval()
    res = evaluate(scorer(h_best), data, split, seed=j["split"])
    if os.environ.get("SAVE_SCORES"):   # optional: keep per-pair scores and labels for curve analyses
        test, train = split["test"], split["train"]
        pt = within_pairs(test)
        qi, ci = np.meshgrid(np.arange(len(test)), np.arange(len(train)), indexing="ij")
        np.savez_compressed(os.path.join(os.environ["SAVE_SCORES"], "%s__s%d.npz" % (
            "".join(ch if ch.isalnum() else "_" for ch in j["name"]), j["split"])),
            tt_score=scorer(h_best)(pt), tt_label=comember_matrix(data, test, test)[np.triu_indices(len(test), 1)],
            tr_score=scorer(h_best)(np.stack([test[qi.ravel()], train[ci.ravel()]], 1)).reshape(len(test), len(train)),
            tr_label=comember_matrix(data, test, train))
    if node_head:   # post-hoc Correct & Smooth with the training labels, alphas chosen on validation
        with torch.no_grad():
            P0 = torch.sigmoid(model.node_logits(h_best))
            S = norm_adj(E, data.n, dev)
            mask = torch.zeros(data.n, dtype=torch.bool, device=dev); mask[tr_idx] = True
            def gscorer(G):
                def f(pairs):
                    out = []
                    for i in range(0, len(pairs), 500000):
                        pt = torch.tensor(pairs[i:i + 500000], dtype=torch.long, device=dev)
                        out.append(pair_from_probs(G, pt).float().cpu().numpy())
                    return np.concatenate(out) if out else np.array([])
                return f
            best_cs = (-1.0, None, None)
            for ac in (0.2, 0.35, 0.5, 0.8, 0.95):
                for a_s in (0.2, 0.35, 0.5, 0.8, 0.95):
                    G = correct_and_smooth(P0, Yt, mask, S, ac, a_s)
                    v = val_auprc(gscorer(G), data, split)
                    if v > best_cs[0]:
                        best_cs = (v, (ac, a_s), G)
        res["cs"] = {**evaluate(gscorer(best_cs[2]), data, split, seed=j["split"]),
                     "val_auprc": best_cs[0], "alpha_c": best_cs[1][0], "alpha_s": best_cs[1][1]}
    return {**j, **res, "val_auprc": best, "best_step": best_step, "steps": step,
            "sec": round(time.time() - t0, 1), "gates": model.gnn.report(),
            "n_params": sum(p.numel() for p in model.parameters()), "device": str(dev),
            "history": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "gat"))
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nshards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    ap.add_argument("--max_steps", type=int, default=600)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--only", default=None, help="run only configs whose name contains this string")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--suite", default="audit", choices=["audit", "v3", "v4", "v5", "v6"],
                    help="audit = the original 40 configs; v3 = revised architecture (gat3.py)")
    a = ap.parse_args()

    jobs = job_list(range(a.splits), a.suite)
    if a.only:
        jobs = [j for j in jobs if a.only in j["name"]]
    if a.list:
        for i, j in enumerate(jobs):
            print("%4d  shard %d  s%d  %s" % (i, i % a.nshards, j["split"], j["name"]))
        print("%d jobs, %d configs" % (len(jobs), len(configs())))
        return

    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    os.makedirs(a.out, exist_ok=True)
    mine = [j for i, j in enumerate(jobs) if i % a.nshards == a.shard]
    meta = {"torch": torch.__version__, "python": platform.python_version(), "device": str(dev),
            "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "shard": a.shard, "nshards": a.nshards, "n_jobs_shard": len(mine), "max_steps": a.max_steps}
    json.dump(meta, open(os.path.join(a.out, "_meta_shard%d.json" % a.shard), "w"), indent=1)
    print("shard %d/%d: %d jobs on %s %s" % (a.shard, a.nshards, len(mine), dev, meta["gpu"] or ""), flush=True)

    for k, j in enumerate(mine, 1):
        f = fname(a.out, j)
        if os.path.exists(f):
            continue
        r = run(j, dev, max_steps=a.max_steps, patience=a.patience)
        tmp = f + ".tmp"
        json.dump(r, open(tmp, "w"), indent=1); os.replace(tmp, f)     # atomic: no half-written results
        print("[%d/%d] %-38s s%d  tt AUPRC %.3f P@10 %.3f | tr AUPRC %.3f P@10 %.3f MRR %.3f | best %d/%d  %.0fs" % (
            k, len(mine), j["name"], j["split"], r["tt"]["auprc"], r["tt"]["p@10"], r["tr"]["auprc"],
            r["tr"]["p@10"], r["tr"]["mrr"], r["best_step"], r["steps"], r["sec"]), flush=True)
    print("shard %d finished" % a.shard, flush=True)


if __name__ == "__main__":
    main()

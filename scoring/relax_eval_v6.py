#!/usr/bin/env python3
"""Paper-grade evaluation pipeline for RAbD58 sampled PDBs.

For each (model, ctx, sample) under results/<compare-root>/<model>/<ts_dir>/:
  Stage 1: PDBFixer → OpenMM AMBER99 minimize (subprocess in cgw_FMAb env, 90s timeout)
  Stage 2: PyRosetta FastRelax (CDR+nbrs) + InterfaceAnalyzer (set_pack_input=True, set_pack_separated=True)
  → write per-row CSV with relaxed_dG, dSASA

Driver runs in **pyrosetta env**. Resumable via output CSV.

Partners string derived from metadata.json identifier (e.g. "1a14_H_L_N" -> "HL_N").
H3 region (chain/first/last) read from metadata.json items[*] where tag == "H_CDR3".
"""
import os as _os

# Paths can be overridden with environment variables. The defaults are the ones
# used by the environment that produced these results.
#   ABFLOWMENT_CODE     model and training code root
#   ABFLOWMENT_DATA     processed SAbDab data and benchmark files
#   ABFLOWMENT_SAMPLES  sampling and scoring outputs
#   ABFLOWMENT_WORK     analysis scripts and split definitions
ABFLOWMENT_CODE = _os.environ.get('ABFLOWMENT_CODE', '/home/jovyan/AbFlowment/nca_fmAb_prior/diffab_cohesive_embed')
import argparse, csv, json, os, sys, time, subprocess, multiprocessing as mp, shutil, glob
csv.field_size_limit(10**7)

sys.path.insert(0, ABFLOWMENT_CODE + "")
from diffab.tools.relax.pyrosetta_relaxer import run_pyrosetta
from diffab.tools.relax.base import RelaxTask

STAGE1_PYTHON = _os.environ.get("ABFLOWMENT_OMM_PYTHON",
                                "/home/jovyan/envs/omm/bin/python")   # CUDA openmm (H200)
STAGE1_WORKER = ABFLOWMENT_CODE + "/tools_gw/relax/relax_one_pdb_openmm.py"

_R = None
_sfxn = None


def _worker_init(quiet=True):
    global _R, _sfxn
    import pyrosetta as pr
    from pyrosetta import rosetta as R
    flags = "-ignore_unrecognized_res true -ex1 -ex2aro -use_input_sc -detect_disulf -constant_seed"
    if quiet: flags += " -mute all"
    try: pr.init(flags, silent=quiet, set_logging_handler=(not quiet))
    except TypeError: pr.init(flags)
    _R = R
    _sfxn = R.core.scoring.get_score_function()


def _score_pdb(pdb_path, partners):
    pose = _R.core.pose.Pose()
    _R.core.import_pose.pose_from_file(pose, pdb_path)
    iam = _R.protocols.analysis.InterfaceAnalyzerMover()
    iam.set_interface(partners)
    iam.set_scorefunction(_sfxn)
    if hasattr(iam, "set_pack_input"): iam.set_pack_input(True)
    if hasattr(iam, "set_pack_separated"): iam.set_pack_separated(True)
    iam.apply(pose)
    dG = float(iam.get_interface_dG()) if hasattr(iam, "get_interface_dG") else 0.0
    dSASA = float(iam.get_interface_delta_sasa()) if hasattr(iam, "get_interface_delta_sasa") else 0.0
    return dG, dSASA


def _do_one(job):
    (model, ctx, sample, src_pdb, ws_dir, h3_chain, h3_first, h3_last, partners,
     stage1_timeout, max_iter) = job
    row = {
        "model": model, "ctx": ctx, "sample": sample,
        "stage1": "", "stage2": "",
        "openmm_pdb": "", "rosetta_pdb": "",
        "relaxed_dG": "", "dSASA": "", "partners": partners,
        "elapsed_s1": "", "elapsed_s2": "", "kept": 0, "error": "",
    }
    os.makedirs(ws_dir, exist_ok=True)
    work_pdb = os.path.join(ws_dir, f"{sample}.pdb")
    openmm_pdb = os.path.join(ws_dir, f"{sample}_openmm.pdb")
    rosetta_pdb = os.path.join(ws_dir, f"{sample}_rosetta.pdb")

    # === Stage 1 ===
    t1 = time.time()
    if os.path.exists(openmm_pdb) and os.path.getsize(openmm_pdb) > 0:
        row["stage1"] = "skipped_done"
    else:
        try:
            shutil.copy(src_pdb, work_pdb)
        except Exception as e:
            row["stage1"] = "copy_fail"; row["error"] = f"copy:{e}"; return row
        cmd = [STAGE1_PYTHON, STAGE1_WORKER, "--in-pdb", work_pdb, "--out-pdb", openmm_pdb,
               "--h3-chain", str(h3_chain), "--h3-first", str(h3_first), "--h3-last", str(h3_last),
               "--max-iter", str(max_iter)]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=stage1_timeout)
            if proc.returncode != 0 or not os.path.exists(openmm_pdb):
                row["stage1"] = "openmm_failed"
                row["error"] = (proc.stderr or b"")[:300].decode("utf-8","ignore")
                row["elapsed_s1"] = round(time.time()-t1,1); return row
            row["stage1"] = "success"
        except subprocess.TimeoutExpired:
            row["stage1"] = "timeout"; row["error"] = f">{stage1_timeout}s"
            row["elapsed_s1"] = round(time.time()-t1,1); return row
        except Exception as e:
            row["stage1"] = "subproc_exc"; row["error"] = str(e)[:300]
            row["elapsed_s1"] = round(time.time()-t1,1); return row
    row["elapsed_s1"] = round(time.time()-t1,1)
    row["openmm_pdb"] = openmm_pdb

    # === Stage 2 ===
    t2 = time.time()
    if not (os.path.exists(rosetta_pdb) and os.path.getsize(rosetta_pdb)>0):
        task = RelaxTask(
            in_path=work_pdb, current_path=openmm_pdb, info={}, status="created",
            flexible_residue_first=(h3_chain, int(h3_first), ' '),
            flexible_residue_last=(h3_chain, int(h3_last), ' '),
        )
        try:
            task = run_pyrosetta(task)
        except Exception as e:
            row["stage2"] = "fastrelax_exc"; row["error"] = str(e)[:300]
            row["elapsed_s2"] = round(time.time()-t2,1); return row
        if task.status != "success" or not os.path.exists(rosetta_pdb):
            row["stage2"] = "fastrelax_failed"; row["error"] = "no output"
            row["elapsed_s2"] = round(time.time()-t2,1); return row
    row["rosetta_pdb"] = rosetta_pdb
    try:
        dG, dSASA = _score_pdb(rosetta_pdb, partners)
        row["stage2"] = "success"
        row["relaxed_dG"] = round(dG,3); row["dSASA"] = round(dSASA,1)
    except Exception as e:
        row["stage2"] = "score_exc"; row["error"] = str(e)[:300]
        row["elapsed_s2"] = round(time.time()-t2,1); return row
    row["elapsed_s2"] = round(time.time()-t2,1); row["kept"] = 1
    return row


def _enumerate_jobs(compare_root, workspace, models, stage1_timeout, max_iter):
    jobs = []
    for model in models:
        model_root = os.path.join(compare_root, model)
        ts_dirs = sorted(glob.glob(os.path.join(model_root, "*/")))
        if not ts_dirs: continue
        ts_dir = ts_dirs[0]
        ctx_dirs = sorted(glob.glob(os.path.join(ts_dir, "*_*_*_*_*/")))
        for cdir in ctx_dirs:
            meta_path = os.path.join(cdir, "metadata.json")
            if not os.path.exists(meta_path): continue
            with open(meta_path) as f: meta = json.load(f)
            ident = meta["identifier"]      # e.g. "1a14_H_L_N"
            parts = ident.split("_")
            ab = parts[1] + parts[2]
            ag = "".join(parts[3:])
            partners = f"{ab}_{ag}"
            # find H_CDR3 item
            item = next((it for it in meta["items"] if it.get("tag")=="H_CDR3"), None)
            if item is None: continue
            h3_chain = item["residue_first"][0]
            h3_first = int(item["residue_first"][1])
            h3_last  = int(item["residue_last"][1])
            ctx = ident
            ws_dir = os.path.join(workspace, model, ctx)
            # reference
            ref_pdb = os.path.join(cdir, "reference.pdb")
            if os.path.exists(ref_pdb):
                jobs.append((model, ctx, "reference", ref_pdb, ws_dir,
                             h3_chain, h3_first, h3_last, partners, stage1_timeout, max_iter))
            # samples
            sample_dir = os.path.join(cdir, "H_CDR3")
            if os.path.isdir(sample_dir):
                for fn in sorted(os.listdir(sample_dir)):
                    if fn.endswith(".pdb") and not fn.startswith("REF"):
                        sample = fn[:-4]
                        jobs.append((model, ctx, sample, os.path.join(sample_dir, fn), ws_dir,
                                     h3_chain, h3_first, h3_last, partners, stage1_timeout, max_iter))
    return jobs


def _already_done(out_csv):
    done = set()
    if not os.path.isfile(out_csv) or os.path.getsize(out_csv)==0: return done
    try:
        with open(out_csv) as f:
            for r in csv.DictReader(f):
                k = (r.get("model",""), r.get("ctx",""), r.get("sample",""))
                if all(k): done.add(k)
    except: pass
    return done


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--compare-root", required=True,
                   help="e.g. results/compare3_v2")
    p.add_argument("--workspace", required=True,
                   help="e.g. results/compare3_v2/_relax_workspace")
    p.add_argument("--out-csv", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--n-jobs", type=int, default=24)
    p.add_argument("--stage1-timeout", type=int, default=90)
    p.add_argument("--max-iter", type=int, default=500)
    args = p.parse_args()

    jobs_all = _enumerate_jobs(args.compare_root, args.workspace, args.models,
                               args.stage1_timeout, args.max_iter)
    done = _already_done(args.out_csv)
    jobs = [j for j in jobs_all if (j[0], j[1], j[2]) not in done]
    print(f"[INFO] total jobs: {len(jobs_all)} | already done: {len(done)} | pending: {len(jobs)}", flush=True)
    if not jobs:
        print("[DONE] nothing to run", flush=True); return

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    write_header = (not os.path.isfile(args.out_csv)) or os.path.getsize(args.out_csv)==0
    fieldnames = ["model","ctx","sample","stage1","stage2","openmm_pdb","rosetta_pdb",
                  "relaxed_dG","dSASA","partners","elapsed_s1","elapsed_s2","kept","error"]
    t0 = time.time()
    with open(args.out_csv,"a",newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header: w.writeheader()
        with mp.Pool(args.n_jobs, initializer=_worker_init) as pool:
            for i, r in enumerate(pool.imap_unordered(_do_one, jobs), 1):
                w.writerow(r); f.flush()
                if i % 20 == 0 or i == len(jobs):
                    eta = (len(jobs)-i)*(time.time()-t0)/max(i,1)/60
                    print(f"  [{i}/{len(jobs)}] {r['model']}/{r['ctx']}/{r['sample']}: "
                          f"s1={r['stage1']} s2={r['stage2']} dG={r['relaxed_dG']} ETA={eta:.0f}min", flush=True)
    print(f"\n[DONE] elapsed={(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()

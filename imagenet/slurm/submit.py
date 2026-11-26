import argparse
from pathlib import Path
import subprocess
import os
from datetime import datetime


def submit_job(
    config_path: Path,
    workdir: str,
    sbatch_file: str = "slurm/ablation_h200.sbatch",
    dependency_job_id: str | None = None,
) -> str:
    """Submit a single sbatch job. Returns the job ID as a string."""
    config_path_str = str(config_path)

    cmd = [
        "sbatch",
        "--parsable",           # print only the job ID to stdout
        "-J", config_path.stem,
        f"--export=ALL,WORKDIR={workdir},CONFIG={config_path_str}",
    ]
    if dependency_job_id:
        cmd += [f"--dependency=afterany:{dependency_job_id}"]
    cmd.append(sbatch_file)

    print(f"Submitting: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=True, text=True, capture_output=True)
    job_id = result.stdout.strip()
    print(f"  -> job {job_id}" + (f" (depends on {dependency_job_id})" if dependency_job_id else ""))
    return job_id


def get_workdir(config_path: Path, root: Path) -> str:
    config_path = Path(config_path)
    root = Path(root)
    now = datetime.now().strftime("%Y-%m-%d_%H-%M")
    name = f"{config_path.stem}_{now}"
    return str(root / name)


def submit_chain(
    config_path: Path,
    workdir: str,
    n: int,
    sbatch_file: str,
) -> list[str]:
    """Submit n chained jobs for the same workdir. Returns list of job IDs."""
    job_ids = []
    prev_id = None
    for i in range(n):
        job_id = submit_job(
            config_path=config_path,
            workdir=workdir,
            sbatch_file=sbatch_file,
            dependency_job_id=prev_id,
        )
        job_ids.append(job_id)
        prev_id = job_id
    return job_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_dir", type=Path,
                        help="Path to a single .yaml config or a directory of configs.")
    parser.add_argument("-n", "--num_runs", type=int, default=1,
                        help="Number of chained SLURM jobs to submit (each depends on the previous).")
    parser.add_argument("--sbatch", type=str, default="slurm/ablation_h200.sbatch",
                        help="SBATCH script to use.")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Resume an existing run by specifying its workdir. Skips timestamp-based workdir creation.")
    args = parser.parse_args()

    if args.resume is not None:
        workdir = str(args.resume)
        config_path = args.config_dir
        submit_chain(config_path, workdir=workdir, n=args.num_runs, sbatch_file=args.sbatch)
    elif args.config_dir.is_file() and args.config_dir.suffix == ".yaml":
        workdir = get_workdir(args.config_dir, "runs")
        submit_chain(args.config_dir, workdir=workdir, n=args.num_runs, sbatch_file=args.sbatch)
    else:
        for config_path in sorted(args.config_dir.glob("*.yaml")):
            workdir = get_workdir(config_path, f"runs/{args.config_dir.name}")
            submit_chain(config_path, workdir=workdir, n=args.num_runs, sbatch_file=args.sbatch)


if __name__ == "__main__":
    main()
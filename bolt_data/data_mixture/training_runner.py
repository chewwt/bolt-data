import argparse
import json
import os
import logging
from pathlib import Path
from rich.logging import RichHandler
import subprocess
import torch
from time import sleep


SAVE_PATH = "bolt_data/data_mixture/out"
WANDB_PROJ = "bolt_dm_qwen4b"  # Need to tally with trainer and evaluator,


def main(args):
    torch.manual_seed(0)

    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )

    comms_path = Path(args.save_path) / "comms"
    run_root = Path(args.run_root) if args.run_root else None

    if args.require_n_devices and torch.cuda.device_count() != args.require_n_devices:
        raise SystemExit(
            f"Refusing to start: {torch.cuda.device_count()} GPUs visible but "
            f"--require_n_devices {args.require_n_devices}. Set CUDA_VISIBLE_DEVICES "
            f"to exactly {args.require_n_devices} GPUs; effective batch size (and so "
            f"the objective) depends on it."
        )

    # Trials attempted so far by THIS process. A trial counts once it has been
    # locked and run, whether it trained or failed -- both consume a slot of
    # the budget.
    done = 0

    while True:
        done += runner(
            comms_path,
            args.wandb_proj,
            no_wandb=args.no_wandb,
            main_process_port=args.main_process_port,
            run_root=run_root,
            max_trials=None if args.max_trials is None else args.max_trials - done,
        )

        if args.max_trials is not None and done >= args.max_trials:
            logging.info(f"Reached --max_trials {args.max_trials}; exiting")
            break

        if args.dont_loop:
            break

        sleep(10)


def runner(
    comms_path: Path,
    wandb_proj: str = WANDB_PROJ,
    no_wandb: bool = False,
    main_process_port: int = None,
    run_root: Path = None,
    max_trials: int = None,
):
    """Process queued jobs; returns how many trials this pass attempted.

    `max_trials` caps that count, so the caller can stop after a fixed number of
    training runs instead of serving the queue forever.
    """

    n_done = 0

    for p in os.scandir(str(comms_path)):
        if max_trials is not None and n_done >= max_trials:
            break

        run_config_path = Path(p)

        if run_config_path.suffix != ".json":
            continue

        if not run_config_path.exists():
            continue

        # Claim with O_EXCL rather than exists() + touch(): the test and the
        # create must be one operation, or two runners polling this dir can both
        # see it unlocked and train the same trial. The gap matters because the
        # contenders can be different hosts -- a queue on NFS is served by a
        # runner on each. Atomic across clients: NFSv4's EXCLUSIVE create
        # carries a verifier for exactly this.
        lock_path = run_config_path.parent / f"{run_config_path.stem}.lock"

        try:
            os.close(os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        except OSError as e:
            # Transient trouble reaching the queue; leave the job for the next
            # pass rather than killing a runner that has days of work left.
            logging.warning(f"Could not claim {run_config_path.name}: {e!r}")
            continue

        n_done += 1

        try:
            logging.info(f"Processing [black on cyan]{run_config_path.name}[/black on cyan]", extra={"markup": True})

            with run_config_path.open("r") as f:
                run_config_dict = json.load(f)

            if run_root is not None:
                # function_learner wrote an output_dir on ITS host. A runner on
                # another machine must train to its own local disk instead.
                trial_id = run_config_dict["params"]["run_name"]
                local_dir = Path(run_root) / (trial_id if trial_id.startswith("run_") else f"run_{trial_id}")
                local_dir.mkdir(parents=True, exist_ok=True)
                run_config_dict["params"]["output_dir"] = str(local_dir)

                with run_config_path.open("w") as f:
                    json.dump(run_config_dict, f)

            # call script
            cmd = [
                "accelerate", "launch",
                "--num_processes", str(torch.cuda.device_count()),
            ]

            if main_process_port is not None:
                # accelerate defaults MASTER_PORT to 29500; concurrent runners
                # on one host must each get their own rendezvous port.
                cmd += ["--main_process_port", str(main_process_port)]

            cmd += [
                "-m", "bolt_data.data_mixture.train_script",
                "--run_config_path", str(run_config_path),
                "--wandb_proj", wandb_proj,
            ]

            if no_wandb:
                cmd.append("--no_wandb")

            subprocess.run(cmd, check=True)

            # delete json file when done training
            run_config_path.unlink()
            logging.info(f"Done [black on cyan]{run_config_path.name}[/black on cyan]", extra={"markup": True})

        except Exception as e:
            logging.warning(f"Error with {run_config_path} {e}. Skipping and deleting config file")

            # Unconditional: the lock goes away in `finally`, so a config left in
            # place is picked up again on the next pass and fails identically
            # forever. Covers configs that failed to even parse, too.
            run_config_path.unlink(missing_ok=True)

        finally:
            lock_path.unlink(missing_ok=True)

    return n_done


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--wandb_proj", default=WANDB_PROJ, type=str, help="WANDB project to save to")
    parser.add_argument("--save_path", default=SAVE_PATH, type=str, help="Path to save to")
    parser.add_argument("--dont_loop", action="store_true", help="Flag to not loop trainer")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Train fully offline: no wandb run, no artifact upload")
    parser.add_argument("--main_process_port", default=None, type=int,
                        help="accelerate rendezvous port; must differ per concurrent runner")
    parser.add_argument("--run_root", default=None, type=str,
                        help="Train into <run_root>/run_<trial_id> on THIS host instead of "
                             "the output_dir function_learner wrote. Required when running "
                             "on a host that does not share function_learner's filesystem.")
    parser.add_argument("--require_n_devices", default=None, type=int,
                        help="Refuse to start unless exactly N GPUs are visible. Use 2: "
                             "device count sets effective batch size, and so the objective.")
    parser.add_argument("--max_trials", default=None, type=int,
                        help="Exit after attempting this many trials (successes and "
                             "failures both count). Default: serve the queue forever. "
                             "Use it to lend a host a bounded amount of work.")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)

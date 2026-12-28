"""
Copies Peter Potapov's annual land cover and vegetation rasters from his bucket (land-researcher account, us-west-2)
to gfw2-data (WRI main account, us-east-1), organizing them by year and giving them informative names. For example:

s3://wri-lcl-peter/global_lcluc_wri/product_v1.1/TCC/00N_000E/2020.tif
--> s3://gfw2-data/global_lcluc/product_v1_1/standard/TCC/2020/00N_000E_TCC_2020.tif

No single login can read the source and write to the destination, so S3 can't copy directly between the buckets.
Instead, each worker downloads a raster with one login and uploads it with the other.

By default, this only PREVIEWS what would be copied. Nothing is copied without --execute.
It is safe to rerun: rasters that are already in the destination are skipped. If a run stops partway, just run it again.
Rasters that changed at the source since they were copied are reported, but only replaced with --overwrite.

Every run writes a log to logs/. Cluster runs also add the worker logs and upload the combined log to s3 (skip with --no_log).

Created entirely by Claude Code in session 'Reorganize Peter's land cover GeoTIFFs across AWS'

Run from /mnt/c/GIS/git/AFOLU_GHG_flux_model/

Log in to the source AWS account land-researcher (needed again whenever the login expires):
aws sso login --profile land-researcher

Preview everything (no cluster needed):
python -m src.LULUCF.scripts.preprocessing.copy_next_gen_land_cover_to_s3 -v 1.1

Small test without a cluster:
python -m src.LULUCF.scripts.preprocessing.copy_next_gen_land_cover_to_s3 -v 1.1 --tiles 00N_000E --years 2020 --run_local --execute

Small test with a cluster:
python -m src.utilities.create_cluster -cn LC_copy -n 2 -m 4
python -m src.LULUCF.scripts.preprocessing.copy_next_gen_land_cover_to_s3 -v 1.1 --tiles 00N_000E 00N_010E --years 2020 2021 -cn LC_copy --execute

Full run:
python -m src.utilities.create_cluster -cn LC_copy -n 20 -m 4
python -m src.LULUCF.scripts.preprocessing.copy_next_gen_land_cover_to_s3 -v 1.1 -cn LC_copy --execute
"""

import argparse
import os
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from dask.distributed import Client, as_completed

# Project imports
from src.utilities import log_utilities as lu
from src.utilities import universal_utilities as uu

STAGE = "copy_next_gen_land_cover"

SRC_BUCKET = "wri-lcl-peter"
SRC_REGION = "us-west-2"
DST_BUCKET = "gfw2-data"
DST_REGION = "us-east-1"

# Dataset name: (source folder, destination folder, pattern in destination file names)
DATASETS = {
    "LCLU": ("lclu", "standard/LCLU", "LCLU"),
    "TCC": ("TCC", "standard/TCC", "TCC"),
    "TCH": ("TCH", "standard/TCH", "TCH"),
    "TCC_change": ("Change2", "standard/TCC_change", "TCC_change"),
    "TCC_incl_landuse": ("WVSC_within_landuse/TCC", "WVSC_incl_landuse/TCC", "TCC_incl_landuse"),
    "TCH_incl_landuse": ("WVSC_within_landuse/TCH", "WVSC_incl_landuse/TCH", "TCH_incl_landuse"),
    "TCC_change_incl_landuse": ("WVSC_within_landuse/Change2", "WVSC_incl_landuse/TCC_change", "TCC_change_incl_landuse"),
}

# [tile_id]/[year].tif, e.g., 00N_000E/2020.tif
SRC_FILE_RE = re.compile(r"^(\d{2}[NS]_\d{3}[EW])/(\d{4})\.tif$")

MAX_ATTEMPTS = 3
MAX_ITEMS_PRINTED = 50  # Runs with more rasters than this don't print a line for each one in the terminal (still logged)
MAX_LOCAL_GB = 20  # Keeps large copies from accidentally going through a laptop


# Credentials that can't be printed. Dask logs the arguments of failed tasks, and logs are uploaded to a public s3 folder.
class HiddenCreds(dict):
    def __repr__(self):
        return "<credentials hidden>"

    __str__ = __repr__


def make_client(creds, region):
    return boto3.client("s3", region_name=region, **creds)


# Gets current credentials for a profile. boto3 renews temporary ones as long as the SSO login itself is still valid.
def current_creds(session):
    creds = session.get_credentials()
    if creds is None:
        raise RuntimeError(f"No credentials found for AWS profile '{session.profile_name}'")
    creds = creds.get_frozen_credentials()
    return HiddenCreds(
        aws_access_key_id=creds.access_key,
        aws_secret_access_key=creds.secret_key,
        aws_session_token=creds.token,
    )


# Lists all objects under a prefix as {key: (size, last modified)}
def list_objects(client, bucket, prefix):
    objects = {}
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            objects[obj["Key"]] = (obj["Size"], obj["LastModified"])
    return objects


def src_prefix(dataset, version):
    return f"global_lcluc_wri/product_v{version}/{DATASETS[dataset][0]}/"


def dst_prefix(dataset, version):
    return f"global_lcluc/product_v{version.replace('.', '_')}/{DATASETS[dataset][1]}/"


def dst_key_for(dataset, version, tile_id, year):
    return f"{dst_prefix(dataset, version)}{year}/{tile_id}_{DATASETS[dataset][2]}_{year}.tif"


# Compares source and destination listings for one dataset.
# Returns the rasters to copy, those that differ from what was already copied, the number already copied,
# and any source objects whose names aren't [tile_id]/[year].tif.
def plan_dataset(dataset, version, src_objects, dst_objects, years=None, tiles=None):
    to_copy, changed, unexpected = [], [], []
    n_done = 0
    prefix = src_prefix(dataset, version)

    for src_key, (size, src_modified) in sorted(src_objects.items()):
        match = SRC_FILE_RE.match(src_key[len(prefix):])
        if not match:
            unexpected.append(src_key)
            continue

        tile_id, year = match.group(1), int(match.group(2))
        if (years and year not in years) or (tiles and tile_id not in tiles):
            continue

        item = {"dataset": dataset, "tile_id": tile_id, "year": year, "size": size,
                "src_key": src_key, "dst_key": dst_key_for(dataset, version, tile_id, year)}

        existing = dst_objects.get(item["dst_key"])
        if existing is None:
            to_copy.append(item)
        elif existing[0] != size or existing[1] < src_modified:
            changed.append(item)
        else:
            n_done += 1

    return to_copy, changed, n_done, unexpected


# Copies one raster. Runs on a worker.
# Errors are returned rather than raised so that main can decide whether to retry.
def copy_raster(item, src_creds, dst_creds, is_large_run):
    logger_worker = lu.setup_logging_worker()
    start = time.time()

    try:
        src_client = make_client(src_creds, SRC_REGION)
        dst_client = make_client(dst_creds, DST_REGION)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = os.path.join(tmp_dir, "raster.tif")
            src_client.download_file(SRC_BUCKET, item["src_key"], tmp_path)

            downloaded = os.path.getsize(tmp_path)
            if downloaded != item["size"]:
                return f"Downloaded {downloaded} bytes but expected {item['size']}"

            dst_client.upload_file(tmp_path, DST_BUCKET, item["dst_key"],
                                   ExtraArgs={"ContentType": "image/tiff",
                                              "Metadata": {"source": f"s3://{SRC_BUCKET}/{item['src_key']}"}})

        lu.print_and_log(f"Copied {item['dst_key']} ({item['size'] / 1e6:.1f} MB) in {round(time.time() - start)} seconds: "
                         f"{uu.timestr()}", is_large_run, logger_worker)
        return None
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        lu.print_and_log(f"ERROR copying {item['src_key']}: {error}: {uu.timestr()}", is_large_run, logger_worker)
        return error


# Runs all copies, keeping only a limited number queued so that every task starts with fresh credentials.
# Returns a list of (item, error) for rasters that couldn't be copied.
def run_copies(client, items, get_src_creds, get_dst_creds, max_queued, main_logger):
    queue = deque((item, 1) for item in items)
    running = {}
    failed = []
    n_copied, gb_copied = 0, 0
    login_error = None
    completed = as_completed()
    is_large_run = len(items) > MAX_ITEMS_PRINTED

    def submit_next():
        nonlocal login_error
        if not queue or login_error:
            return
        try:
            src_creds, dst_creds = get_src_creds(), get_dst_creds()
        except Exception as e:
            login_error = f"{type(e).__name__}: {e}"
            main_logger.info(f"Can't get AWS credentials, so no more copies will be started: {login_error}: {uu.timestr()}")
            return
        item, attempt = queue.popleft()
        future = client.submit(copy_raster, item, src_creds, dst_creds, is_large_run, pure=False, retries=0)
        running[future.key] = (item, attempt)
        completed.add(future)

    for _ in range(max_queued):
        submit_next()

    for future in completed:
        item, attempt = running.pop(future.key)
        # A future only raises if its worker was lost
        try:
            error = future.result()
        except Exception as e:
            error = f"Worker problem: {type(e).__name__}"

        if error is None:
            n_copied += 1
            gb_copied += item["size"] / 1e9
            if n_copied % 50 == 0 or n_copied == len(items):
                main_logger.info(f"Copied {n_copied} of {len(items)} rasters ({gb_copied:.1f} GB): {uu.timestr()}")
        elif attempt < MAX_ATTEMPTS:
            main_logger.info(f"Will retry {item['src_key']}: {error}: {uu.timestr()}")
            queue.append((item, attempt + 1))
        else:
            failed.append((item, error))

        submit_next()

    failed.extend((item, f"Not copied: {login_error}") for item, _ in queue)
    return failed


# Makes the full copying plan by listing both buckets, one thread per dataset and bucket
def make_plan(datasets, version, src_client, dst_client, years, tiles):
    with ThreadPoolExecutor(max_workers=2 * len(datasets)) as pool:
        src = {d: pool.submit(list_objects, src_client, SRC_BUCKET, src_prefix(d, version)) for d in datasets}
        dst = {d: pool.submit(list_objects, dst_client, DST_BUCKET, dst_prefix(d, version)) for d in datasets}
        return {d: plan_dataset(d, version, src[d].result(), dst[d].result(), years, tiles)
                for d in datasets}


def print_plan(plan, main_logger):
    main_logger.info(f"\n{'Dataset':<26}{'To copy':>9}{'GB':>10}{'Already copied':>16}{'Changed':>9}  Years to copy")
    for dataset, (to_copy, changed, n_done, unexpected) in plan.items():
        gb = sum(i["size"] for i in to_copy) / 1e9
        years = sorted({i["year"] for i in to_copy})
        year_range = f"{years[0]}-{years[-1]}" if years else "-"
        main_logger.info(f"{dataset:<26}{len(to_copy):>9}{gb:>10.1f}{n_done:>16}{len(changed):>9}  {year_range}")

        # Flags years with different numbers of tiles, which could mean that the source is incomplete
        per_year = Counter(i["year"] for i in to_copy)
        if n_done == 0 and not changed and len(set(per_year.values())) > 1:
            main_logger.info(f"  WARNING: number of tiles differs between years: {dict(sorted(per_year.items()))}")
        if not (to_copy or changed or n_done):
            main_logger.info("  WARNING: no matching rasters found at the source")
        if unexpected:
            main_logger.info(f"  WARNING: ignoring {len(unexpected)} objects with unexpected names, e.g., {unexpected[0]}")

    examples = [to_copy[0] for to_copy, _, _, _ in plan.values() if to_copy]
    if examples:
        main_logger.info("\nOne example per dataset:")
        for i in examples:
            main_logger.info(f"  s3://{SRC_BUCKET}/{i['src_key']}\n    --> s3://{DST_BUCKET}/{i['dst_key']}")


# Lists, copies and checks the rasters.
# Returns whether the run succeeded and whether any copies were started.
def list_copy_check(args, client, main_logger):
    datasets = args.datasets or list(DATASETS)
    src_session = boto3.Session(profile_name=args.src_profile)
    dst_session = boto3.Session(profile_name=args.dst_profile)

    # These clients renew their own credentials
    src_client = src_session.client("s3", region_name=SRC_REGION)
    dst_client = dst_session.client("s3", region_name=DST_REGION)
    plan_args = (datasets, args.version, src_client, dst_client, args.years, args.tiles)

    main_logger.info(f"Listing the source and destination buckets: {uu.timestr()}")
    try:
        plan = make_plan(*plan_args)
    except (BotoCoreError, ClientError) as e:
        main_logger.info(f"ERROR: Couldn't list the buckets: {e}\n"
                         f"If the login expired, run: aws sso login --profile {args.src_profile}")
        return False, False
    print_plan(plan, main_logger)

    n_changed = sum(len(p[1]) for p in plan.values())
    items = [i for p in plan.values() for i in p[0]]
    if args.overwrite:
        items += [i for p in plan.values() for i in p[1]]
    elif n_changed:
        main_logger.info(f"\n{n_changed} rasters changed at the source since they were copied. Use --overwrite to replace them.")

    total_gb = sum(i["size"] for i in items) / 1e9
    main_logger.info(f"\nTotal to copy: {len(items)} rasters, {total_gb:.1f} GB, "
                     f"about ${total_gb * 0.02:.0f} for transfer between regions (at $0.02/GB)")

    if not args.execute:
        main_logger.info("Preview only. Nothing was copied. Add --execute to copy.")
        return True, False
    if not items:
        main_logger.info("Nothing to copy.")
        return True, False
    if args.run_local and total_gb > MAX_LOCAL_GB:
        main_logger.info(f"ERROR: --run_local is limited to {MAX_LOCAL_GB} GB. Use a cluster for larger copies.")
        return False, False

    main_logger.info(f"Starting to copy {len(items)} rasters: {uu.timestr()}")
    n_threads = sum(client.nthreads().values())
    failed = run_copies(client, items, lambda: current_creds(src_session), lambda: current_creds(dst_session),
                        max(2 * n_threads, 4), main_logger)
    main_logger.info(f"Finished copying: {uu.timestr()}")

    if failed:
        main_logger.info(f"\n{len(failed)} rasters were not copied:")
        by_error = defaultdict(list)
        for item, error in failed:
            by_error[error].append(item["src_key"])
        for error, keys in list(by_error.items())[:20]:
            main_logger.info(f"  {len(keys)} rasters, e.g., {keys[0]}: {error}")

    # Checks the result by listing the buckets again, rather than trusting what the workers reported
    main_logger.info(f"\nChecking the destination against the source: {uu.timestr()}")
    try:
        final = make_plan(*plan_args)
    except (BotoCoreError, ClientError) as e:
        main_logger.info(f"ERROR: Couldn't check the result: {e}\n"
                         f"Run: aws sso login --profile {args.src_profile}\nThen rerun this script.")
        return False, True
    n_missing = sum(len(p[0]) for p in final.values())
    n_different = sum(len(p[1]) for p in final.values())
    n_done = sum(p[2] for p in final.values())
    main_logger.info(f"Copied and matching: {n_done}. Missing: {n_missing}. Different from source: {n_different}.")
    if n_missing or n_different:
        main_logger.info("ERROR: The copy is not complete. Rerun the same command to copy the missing rasters.")
        return False, True
    main_logger.info("All requested rasters are in the destination with matching sizes.")
    return True, True


def main(args):
    if args.execute and not (args.run_local or args.cluster_name):
        sys.exit("--execute needs either --cluster_name or --run_local")

    # Previews don't need a cluster, even if one is named
    use_cluster = args.execute and not args.run_local
    cluster, client = None, None
    if use_cluster:
        cluster, client, _ = uu.connect_to_Coiled_cluster(args.cluster_name, False, False)
    elif args.execute:
        client = Client(processes=False, n_workers=1, threads_per_worker=2, dashboard_address=None)

    try:
        main_logger, main_log_local_path, _ = lu.populate_main_log_header(
            client, cluster, args.log_note, not use_cluster, "N/A- data copy", STAGE)

        start_time = uu.timestr()
        main_logger.info(f"Stage {STAGE} started at: {start_time}")
        main_logger.info(f"Source product version: {args.version}")
        main_logger.info(f"Options: {vars(args)}\n")

        succeeded, started_copying = list_copy_check(args, client, main_logger)
        uu.stage_duration(start_time, uu.timestr(), STAGE, main_logger)

        # As in other scripts, only cluster runs have worker logs to add and are uploaded to s3
        if use_cluster and started_copying and not args.no_log:
            worker_log_local_path = lu.compile_worker_logs(args.no_log, cluster, STAGE, start_time, main_logger)
            uu.stage_duration(start_time, uu.timestr(), f"{STAGE} with worker log compilation", main_logger)
            lu.merge_main_and_worker_upload_logs(args.no_log, main_log_local_path, worker_log_local_path, STAGE)
        else:
            main_logger.info(f"Log saved locally to {main_log_local_path}")
    finally:
        if client:
            client.close()

    if not succeeded:
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Copy next-gen annual land cover rasters to gfw2-data.")
    parser.add_argument("-v", "--version", required=True, help="Peter's product version, e.g., 1.1")
    parser.add_argument("-cn", "--cluster_name", help="Name of a running Coiled cluster")
    parser.add_argument("--execute", action="store_true", help="Actually copy. Without this, only previews.")
    parser.add_argument("--run_local", action="store_true", help="Copy through this computer (small tests only)")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), help="Default: all")
    parser.add_argument("--years", nargs="+", type=int, help="Default: all")
    parser.add_argument("--tiles", nargs="+", help="10x10 degree tile_ids, e.g., 00N_000E. Default: all")
    parser.add_argument("--overwrite", action="store_true", help="Replace rasters that changed at the source")
    parser.add_argument("-ln", "--log_note", help="Note to include in the log")
    parser.add_argument("--no_log", action="store_true", help="Do not compile worker logs or upload the combined log to s3")
    parser.add_argument("--src_profile", default="land-researcher")
    parser.add_argument("--dst_profile", default="default")

    main(parser.parse_args())

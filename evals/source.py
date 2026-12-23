"""Reproduce the reduced train snapshot without persisting raw Retail data."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

DATA = Path(__file__).parent / "data"
REVISION = "d92229001ad574251e4696545abcae1e74c3edaf"
URL = f"https://raw.githubusercontent.com/sierra-research/tau2-bench/{REVISION}/data/tau2/domains/retail/"
HASHES = {
    "tasks.json": "8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8",
    "split_tasks.json": "ed0580ec52575b63fbf76568af42490da6ee7783ecb4aa81af46961291358f20",
    "db.json": "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765",
}


def fetch(name):
    with urlopen(URL + name, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"Checksum mismatch: {name}")
    return json.loads(data)


def project_order(row):
    return {
        "order_id": row["order_id"],
        "status": row["status"],
        "items": [
            {key: item[key] for key in ("item_id", "name", "price", "options")}
            for item in row["items"]
        ],
        "payment_history": [
            {key: payment[key] for key in ("transaction_type", "amount")}
            for payment in row["payment_history"]
        ],
    }


def extract():
    ids = {
        str(c["train"])
        for c in json.loads((DATA / "cases.json").read_text())
        if c["train"] is not None
    }
    if not ids.issubset(set(fetch("split_tasks.json")["train"])):
        raise ValueError("Only train tasks are permitted")
    db = fetch("db.json")
    for task in fetch("tasks.json"):
        if task["id"] not in ids:
            continue
        if task["initial_state"] is not None:
            raise ValueError("Expected unmodified Retail state")
        # Some tasks only reference orders. Resolve owners without any contact lookup.
        owners = set()
        for action in task["evaluation_criteria"]["actions"]:
            args = action["arguments"]
            if action["name"] == "get_user_details":
                owners.add(args["user_id"])
            if args.get("order_id") in db["orders"]:
                owners.add(db["orders"][args["order_id"]]["user_id"])
        (uid,) = owners
        order_ids = db["users"][uid]["orders"]
        if sorted(order_ids) != sorted(k for k, v in db["orders"].items() if v["user_id"] == uid):
            raise ValueError("Inconsistent order ownership")
        yield {
            "train": int(task["id"]),
            "user_id": uid,
            "orders": [project_order(db["orders"][oid]) for oid in order_ids],
        }


def verify():
    expected = [json.loads(row) for row in (DATA / "retail.jsonl").read_text().splitlines()]
    if list(extract()) != expected:
        raise ValueError("Local fixtures differ from pinned Retail")
    print(f"Retail {REVISION}: {len(expected)} train fixtures verified")


if __name__ == "__main__":
    verify()

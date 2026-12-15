#!/usr/bin/env python3
"""Stop a dedicated OCR container after real progress. Allow drain or cancellation."""
import argparse
import base64
import json
import pathlib
import subprocess
import tempfile
import time

import hardware_rpc_test as checks
from hardware_rpc_test import require

INVOICE = "INVOICE 1042 Total USD 125.00 Paid"


def validate_stream(events, provenance, requested, code, error):
    if code == 0:
        require(not error.strip(), error)
        require(len(events) == requested + 1 and set(events[-1]) == {"complete"},
                "expected exactly the requested pages and a final trailer")
        trailer = events[-1]["complete"]
        require(trailer.get("pages") == trailer.get("pagesOk") == requested
                and trailer.get("pagesFailed", 0) == 0, "wrong shutdown page counts")
        events = events[:-1]
    else:
        # grpcurl returns 64 + the gRPC status. The server's grace deadline
        # cancels outstanding calls with this specific Unavailable diagnostic.
        require(code == 78 and error.split() ==
                "ERROR: Code: Unavailable Message: Cancelling all calls".split(),
                f"unexpected grpcurl exit {code}: {error}")
        require(0 < len(events) < requested, "expected a nonempty partial stream")
    require(all(set(event) == {"pageDocument"} for event in events),
            "page failure or unexpected event during shutdown")
    checks.validate_pages([event["pageDocument"] for event in events], provenance,
                          expected_text=INVOICE)
    return "complete" if code == 0 else "cancelled"


def wait_for_progress(client, output, address):
    deadline = time.monotonic() + 120
    while client.poll() is None and time.monotonic() < deadline:
        try:
            first, _ = json.JSONDecoder().raw_decode(output.read_text().lstrip())
        except json.JSONDecodeError:
            time.sleep(.05)
            continue
        require(set(first) == {"pageDocument"}, "expected a typed first page")
        # CPU placement is available after the first inference.
        raw, _ = checks.rpc(address, "GetServiceInfo", "{}", 3)
        info = json.loads(raw)
        require(info.get("engineLoaded") is True, "model not loaded")
        provenance = info["provenance"]
        checks.validate_pages([first["pageDocument"]], provenance, expected_text=INVOICE)
        require(client.poll() is None and '"complete"' not in output.read_text(),
                "RPC must still be active before stopping the container")
        print("Validated first invoice page before shutdown", flush=True)
        return provenance
    raise RuntimeError("no live RPC with a complete first page before shutdown")


def run(args, directory):
    image = base64.b64encode((checks.ROOT / "tests/fixtures/native-invoice.png").read_bytes()).decode()
    request = directory / "request.jsonl"
    output = directory / "output.jsonl"
    errors = directory / "grpcurl.stderr"
    # Avoid blocking either side of the bidirectional stream on a full pipe.
    with request.open("w") as data:
        print(json.dumps({"options": {"model": "LIGHTON_MODEL_0_8B",
              "pageCount": args.pages, "emitPageDocuments": True}}), file=data)
        for number in range(1, args.pages + 1):
            print(json.dumps({"page": {"pageNo": number, "png": image}}), file=data)

    command = ["grpcurl", "-plaintext", "-max-time", "120", "-import-path",
               str(checks.ROOT / "proto"), "-proto", "ai/pipestream/lightonocr/v1/lighton_ocr.proto",
               "-d", "@", args.address, checks.SERVICE + "ParseDocument"]
    with request.open() as data, output.open("w") as out, errors.open("w") as err:
        client = subprocess.Popen(command, stdin=data, stdout=out, stderr=err)
        try:
            provenance = wait_for_progress(client, output, args.address)
            start = time.monotonic()
            subprocess.run(["docker", "stop", "-t", "7", args.container],
                           check=True, capture_output=True, timeout=9)
            elapsed = time.monotonic() - start
            code = client.wait(timeout=3)
        finally:
            if client.poll() is None:
                client.kill()
                client.wait(timeout=3)

    status = subprocess.check_output(["docker", "wait", args.container], text=True, timeout=3).strip()
    require(status == "0", f"server exit {status}")
    require(elapsed < 8, f"shutdown took {elapsed:.3f}s")
    events = checks.decode_events(output.read_text())
    outcome = validate_stream(events, provenance, args.pages, code, errors.read_text())
    require(not args.expect or outcome == args.expect, f"expected {args.expect}, got {outcome}")
    pages = sum("pageDocument" in event for event in events)
    print(f"active-inference shutdown PASS: exit {status}, {elapsed:.3f}s, "
          f"{outcome}, {pages}/{args.pages} valid pages, grpcurl exit {code}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address")
    parser.add_argument("container")
    parser.add_argument("--pages", type=int, choices=(8, 64), default=8)
    parser.add_argument("--expect", choices=("complete", "cancelled"),
                        help="require a specific outcome for a device qualification run")
    parser.add_argument("--output", type=pathlib.Path, help="new directory for raw RPC files")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir()
        run(args, args.output)
    else:
        with tempfile.TemporaryDirectory() as directory:
            run(args, pathlib.Path(directory))


if __name__ == "__main__":
    main()

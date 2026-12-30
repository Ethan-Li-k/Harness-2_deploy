"""Observe G1 or replay existing GUI captures. No live motion mode."""

import argparse
import json
from pathlib import Path

from .runtime.real.backend import GalbotRealBackend, G1DryRunRobot
from .runtime.real.gui import GuiReader, CHANNELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--gui", help="http://host:18080 (GET only)")
    source.add_argument("--snapshot", type=Path, help="offline GUI snapshot JSON")
    parser.add_argument(
        "--captures", type=json.loads, default={}, help="camera -> existing artifact ID"
    )
    parser.add_argument(
        "--scales",
        type=json.loads,
        default={},
        help="camera -> metres per raw depth unit",
    )
    parser.add_argument(
        "--offsets", type=Path, help="JSON mapping arm to flange_from_tcp 4x4"
    )
    sam = parser.add_mutually_exclusive_group()
    sam.add_argument("--sam-checkpoint")
    sam.add_argument(
        "--sam-socket", help="Private local or SSH-forwarded SAM 3.1 socket"
    )
    parser.add_argument(
        "--tool",
        choices=(
            "observe",
            "segment",
            "locate",
            "back_project",
            "move_pose",
            "move_both_pose",
            "grip",
            "triangulate",
            "verify_scale",
        ),
        default="observe",
    )
    parser.add_argument("--args", type=json.loads, default={})
    args = parser.parse_args()
    if args.snapshot and args.captures:
        parser.error("artifact IDs need a GUI origin")
    if not set(args.captures).issubset(CHANNELS):
        parser.error("unknown camera")
    opts = dict(
        scales=args.scales,
        offsets=json.loads(args.offsets.read_text()) if args.offsets else {},
    )
    if args.sam_checkpoint:
        from .runtime.hosts.sam3_local import shared

        opts["sam"] = shared(args.sam_checkpoint)
    elif args.sam_socket:
        from .runtime.real.sam_rpc import RemoteSam

        opts["sam"] = RemoteSam(args.sam_socket)
    if args.gui:
        host = GalbotRealBackend.observe(GuiReader(args.gui), args.captures, **opts)
    else:
        host = GalbotRealBackend(json.loads(args.snapshot.read_text()), **opts)
    if args.tool == "verify_scale":
        camera = args.args.pop("camera")
        result = host.frames[camera].verify_scale(
            scale=host.scales[camera], **args.args
        )
    elif args.tool == "observe":
        result = G1DryRunRobot(host).state()
    else:
        result = host.execute_tool(args.tool, args.args)
    print(
        json.dumps(
            dict(
                mode="dry_run",
                executed=False,
                revision=host.snapshot["revision"],
                captures=args.captures,
                result=result,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()

"""Dorian Gray — explainable detection of synthetic and manipulated images."""

__version__ = "0.1.0"


def main() -> None:
    """CLI: `dorian-gray photo.jpg [more.png ...] [--json] [--method a b] [--no-map] [--map-dir DIR]`,
    `dorian-gray --export-models`, `dorian-gray --info`."""
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(prog="dorian-gray", description="Detect synthetic images and explain the decision.")
    ap.add_argument("images", nargs="*", help="image files to analyse")
    ap.add_argument("--method", nargs="+", choices=["a", "b"], default=["a", "b"])
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    ap.add_argument("--no-map", action="store_true", help="skip the local-consistency map (faster)")
    ap.add_argument("--map-dir", type=Path, help="save each map as <name>_map.png (heat map + region boxes) here")
    ap.add_argument("--export-models", action="store_true", help="copy the chosen experiment models to models/")
    ap.add_argument("--info", action="store_true", help="show version, paths and device")
    args = ap.parse_args()

    if args.info or not (args.images or args.export_models):
        from dorian_gray.config import DATASETS_DIR, device
        print(f"dorian-gray {__version__}\ndatasets dir: {DATASETS_DIR}\ndevice:       {device()}")
        if not args.info:
            ap.print_usage()
        return
    from dorian_gray.detector import Detector, export_models
    if args.export_models:
        export_models()
        print("models exported to models/")
    if args.images:
        detector = Detector(tuple(args.method))
        for path in args.images:
            report, edit = detector.analyse(path, with_map=not args.no_map)
            if args.map_dir and edit and edit["summary"]["available"]:
                from PIL import Image
                from dorian_gray.localize import map_image
                args.map_dir.mkdir(parents=True, exist_ok=True)
                out = args.map_dir / f"{Path(path).stem}_map.png"
                with Image.open(path) as im:
                    map_image(im, edit).save(out)
                report["map"]["png"] = str(out)
            print(json.dumps(report, indent=2) if args.json else f"{path}\n" + "\n".join(report["explanation"]) + "\n")

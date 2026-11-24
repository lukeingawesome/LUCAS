"""Check the training inputs before a run: pairs table, CT protocol table, CT feature store and radiographs.

    python check_inputs.py --pairs pairs.parquet --embeddings ct_features/ --ct-types ct_types.parquet [--check-images]

Prints per-split counts of pairs, CT studies and radiographs kept, and every problem found.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from ct_data import prepare_data  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", required=True)
    p.add_argument("--embeddings", required=True)
    p.add_argument("--ct-types", required=True)
    p.add_argument("--ct-feature", default="s4_patch")
    p.add_argument("--exclude", default="")
    p.add_argument("--check-images", action="store_true")
    a = p.parse_args()
    _, audit = prepare_data(a.pairs, a.embeddings, a.ct_types, a.ct_feature, a.exclude, check_images=a.check_images)
    for split, s in audit["splits"].items():
        print(f"{split:5}  pairs {s['pairs']:>8,}  CT studies {s['studies']:>8,}  radiographs {s['images']:>8,}"
              f"  (CT type untrusted {s['untrusted_type']:,}, mismatched {s['type_mismatch']:,})")
    print("\n".join(audit["errors"]) if audit["errors"] else "inputs ready")
    Path("input_audit.json").write_text(json.dumps(audit, indent=2))
    sys.exit(0 if audit["ready"] else 1)


if __name__ == "__main__":
    main()

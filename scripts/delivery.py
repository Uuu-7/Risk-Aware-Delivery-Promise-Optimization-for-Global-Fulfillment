import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from f4_eta.delivery import MANIFEST, load_manifest, infer_file, verify_delivery, reproduce

parser=argparse.ArgumentParser(description="HSE F4 portable competition handoff")
parser.add_argument("--manifest",type=Path,default=MANIFEST)
sub=parser.add_subparsers(dest="command",required=True)
v=sub.add_parser("verify"); v.add_argument("--full",action="store_true")
p=sub.add_parser("predict"); p.add_argument("--input",required=True); p.add_argument("--output",required=True)
r=sub.add_parser("reproduce"); r.add_argument("--output-dir",default="reproduced/o5_refit")
args=parser.parse_args()
if args.command=="verify": result=verify_delivery(args.manifest,args.full)
elif args.command=="predict": result=infer_file(load_manifest(args.manifest),args.input,args.output)
else: result=reproduce(args.manifest,args.output_dir)
print(json.dumps(result,indent=2,ensure_ascii=False))

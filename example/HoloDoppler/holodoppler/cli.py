# Copyright 2026 Digital Holography Foundation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import json
import sys
from pathlib import Path
import yaml
from pydantic import ValidationError
from .config.generate import generate
from .config.loading import load

def confirm_overwrite(path):
    while True:
        try:
            answer = input(f"{path} already exists. Overwrite it? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if answer in ("y", "yes"):
            return True
        if answer in ("", "n", "no"):
            return False
        print("Please enter y or n.")


def main(argv=None):
    parser=argparse.ArgumentParser(description='Configure and run HoloDoppler.')
    subs=parser.add_subparsers(dest='command',required=True)
    p=subs.add_parser('generate'); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--check',action='store_true')
    p=subs.add_parser("depth-report", help="Render an offline HTML report from a depth scan HDF5 archive.")
    p.add_argument("archive", type=Path)
    for cmd in ('validate','resolve','inspect','run'):
        p=subs.add_parser(cmd); p.add_argument('path',type=Path)
    args=parser.parse_args(argv)
    try:
        if args.command == "depth-report":
            from .outputs.depth_report import render_depth_report
            print(render_depth_report(args.archive))
        elif args.command=='generate':
            print(f'{generate(args.root,args.check)} generated artifacts '+('checked' if args.check else 'written'))
        else:
            cfg=load(args.path)
            if args.command=='run':
                from .outputs.hdf5 import output_path
                path = output_path(cfg)
                if cfg.nsight.enabled:
                    from .runtime import nsight
                    if not nsight.already_profiling():
                        return nsight.launch(cfg, args.path)
                from .runtime.runner import run
                overwrite = path is not None and path.is_file()
                if overwrite and not confirm_overwrite(path):
                    print("Run cancelled.")
                    return 0
                destination = run(cfg, overwrite=overwrite)
                if destination is not None:
                    print(destination)
            elif args.command=='validate': print(f'Valid: {args.path}')
            elif args.command=='resolve': print(yaml.safe_dump(cfg.model_dump(mode='json'),sort_keys=False),end='')
            else: print(json.dumps(cfg.derived(),indent=2))
        return 0
    except (ValidationError,ValueError,OSError,ImportError,RuntimeError,yaml.YAMLError) as exc:
        print(str(exc),file=sys.stderr); return 1

if __name__=='__main__':
    raise SystemExit(main())

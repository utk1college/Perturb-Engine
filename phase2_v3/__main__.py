"""python -m phase2_v3 --work phase2_artifacts_v3_recovery2 <stage>"""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Reviewed mixed-perturbation robustness and paired consistency')
    parser.add_argument('--work', type=Path, default=Path('phase2_artifacts_v3_recovery2'))
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--config', type=Path, default=Path('phase2_v3/config.json'))
    p.add_argument('--exclude-work', type=Path, action='append')
    for name in ('build', 'export-review', 'freeze'):
        p = sub.add_parser(name)
        p.add_argument('--stage', choices=['qualification', 'main'], required=True)
    p = sub.add_parser('import-review')
    p.add_argument('--stage', choices=['qualification', 'main'], required=True)
    p.add_argument('--responses', type=Path, required=True)
    p = sub.add_parser('qualification-decision')
    p.add_argument('--reason', required=True)
    for name in ('qualify', 'pilot', 'seal-final', 'final', 'report', 'preflight', 'package', 'verify-bundles', 'diagnose-generation'):
        sub.add_parser(name)
    for name in ('smoke', 'tune'):
        p = sub.add_parser(name)
        p.add_argument('--model', choices=['qwen', 'llama'], required=True)
    p = sub.add_parser('demo')
    p.add_argument('--model', choices=['qwen', 'llama'], default='qwen')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--question-id')
    p.add_argument('--live', action='store_true')
    p = sub.add_parser('publish')
    p.add_argument('--repo', default='utk1college/Perturb-Engine')
    p.add_argument('--tag', default='phase2-consistency-v3')
    args = parser.parse_args()
    if args.command in ('prepare', 'build', 'export-review', 'import-review', 'freeze', 'diagnose-generation'):
        from . import data
        if args.command == 'prepare':
            data.prepare(args.work, args.config, args.exclude_work)
        elif args.command == 'diagnose-generation':
            data.diagnose_generation(args.work)
        elif args.command == 'import-review':
            data.import_review(args.work, args.stage, args.responses)
        else:
            getattr(data, args.command.replace('-', '_'))(args.work, args.stage)
    elif args.command in ('qualify', 'qualification-decision', 'smoke', 'pilot', 'tune', 'seal-final', 'final'):
        from . import experiment
        if args.command == 'qualification-decision':
            experiment.qualification_decision(args.work, args.reason)
        elif args.command in ('smoke', 'tune'):
            getattr(experiment, args.command)(args.work, args.model)
        else:
            getattr(experiment, args.command.replace('-', '_'))(args.work)
    elif args.command == 'report':
        from .metrics import report
        report(args.work)
    elif args.command == 'preflight':
        from phase2.operations import preflight
        preflight(args.work)
    else:
        from . import operations
        if args.command == 'publish':
            operations.publish(args.work, args.repo, args.tag)
        elif args.command == 'demo':
            operations.demo(args.work, args.model, args.seed, args.question_id, args.live)
        else:
            getattr(operations, args.command.replace('-', '_'))(args.work)


if __name__ == '__main__':
    main()

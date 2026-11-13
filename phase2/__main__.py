"""Usage: python -m phase2 --help."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Phase 2 controlled QLoRA pipeline')
    parser.add_argument('--work', type=Path, default=Path('phase2_artifacts'))
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--config', type=Path, default=Path('phase2/config.json'))
    p = sub.add_parser('build')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p = sub.add_parser('fork-data')
    p.add_argument('--from-work', type=Path, required=True)
    p.add_argument('--config', type=Path, default=Path('phase2/config.repair.json'))
    for name in ('freeze', 'seal-final', 'report', 'preflight', 'package', 'verify-bundles'):
        sub.add_parser(name)
    for name in ('pilot', 'recover-pilot', 'tune'):
        p = sub.add_parser(name)
        p.add_argument('--model', choices=['qwen', 'llama'], required=True)
    p = sub.add_parser('final')
    p.add_argument('--generation', action='store_true')
    p = sub.add_parser('demo')
    p.add_argument('--model', choices=['qwen', 'llama'], default='qwen')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--question-id')
    p = sub.add_parser('publish')
    p.add_argument('--repo', default='utk1college/Perturb-Engine')
    p.add_argument('--tag', default='phase2-redo-v1')
    args = parser.parse_args()
    if args.command == 'fork-data':
        from .repaired_data import fork_data
        fork_data(args.from_work, args.work, args.config)
    elif args.command == 'prepare':
        from .data import prepare
        prepare(args.work, args.config)
    elif args.command == 'build':
        from .data import build
        build(args.work, args.device)
    elif args.command == 'freeze':
        from .data import freeze
        freeze(args.work)
    elif args.command in ('pilot', 'recover-pilot', 'tune', 'seal-final', 'final'):
        from .experiment import pilot, recover_pilot, tune, seal_final, final
        if args.command == 'pilot':
            pilot(args.work, args.model)
        elif args.command == 'recover-pilot':
            recover_pilot(args.work, args.model)
        elif args.command == 'tune':
            tune(args.work, args.model)
        elif args.command == 'seal-final':
            seal_final(args.work)
        else:
            final(args.work, args.generation)
    elif args.command == 'report':
        from .metrics import report
        report(args.work)
    else:
        from . import operations
        if args.command == 'publish':
            operations.publish(args.work, args.repo, args.tag)
        elif args.command == 'demo':
            operations.demo(args.work, args.model, args.seed, args.question_id)
        else:
            getattr(operations, args.command.replace('-', '_'))(args.work)


if __name__ == '__main__':
    main()

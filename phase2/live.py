"""Interactive base/adapter probability-scoring demo, with explicit labels."""
import argparse
import gc
from pathlib import Path

from .common import record_id
from .learning import load, predict_batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--work', type=Path, default=Path('phase2_artifacts'))
    p.add_argument('--model', choices=['qwen', 'llama'], default='qwen')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    import torch
    from peft import PeftModel
    base, tokenizer = load(args.work, args.model)
    adapter = args.work / 'runs' / f'final-{args.model}-augmented-{args.seed}' / 'adapter'
    from .common import adapter_hash
    adapter_hash(adapter)
    model = PeftModel.from_pretrained(base, str(adapter)).eval()
    print('LIVE DEMO: user-entered examples are not benchmark evidence. Blank question exits.')
    while True:
        question = input('Original question: ').strip()
        if not question:
            break
        choices = [input(f'{letter}) ').strip() for letter in 'ABCD']
        variant = input('Syntactic variant (human supplied; not automatically validated): ').strip()
        record = {'id': record_id(question), 'question': question, 'choices': choices,
                  'variants': {'syntactic': {'text': variant}}, 'answer': 'A'}
        requests = [(record, 'original'), (record, 'syntactic')]
        with model.disable_adapter():
            base_predictions = predict_batch(model, tokenizer, requests)
        adapted = predict_batch(model, tokenizer, requests)
        for arm, predictions in [('base', base_predictions), ('augmented', adapted)]:
            print(arm, {axis: pred['answer'] for (_, axis), pred in zip(requests, predictions)})
    del model, base, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()

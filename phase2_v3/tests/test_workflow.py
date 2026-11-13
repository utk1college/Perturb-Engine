"""Exercise the sealed orchestration with synthetic predictions, without a GPU."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from phase2.common import ROOT, adapter_hash, digest, file_hash, read, write
from phase2_v3.common import ARMS, PARTITIONS, SYNTAX_AXES, code_hash
from phase2_v3 import experiment, metrics, operations
from test_v3 import record


class WorkflowTests(unittest.TestCase):
    def test_selected_epochs_final_matrix_reports_and_bundles(self):
        scratch = ROOT / 'phase2_work'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            work = Path(temp)
            cfg = read(ROOT / 'phase2_v3/config.json')
            cfg.update(pilot_size=1, learning_rates=[5e-5], consistency_weights=[.1], bootstrap_samples=50)
            specs = {k:{'repo':v,'revision':'synthetic-test-revision'} for k,v in cfg['models'].items()}
            write(work/'lock.json', {'config':cfg,'config_hash':digest(cfg),'implementation_hash':code_hash(),'models':specs})
            splits = {s:[record(f'The scientist heated the {s} metal. What happened?')] for s in PARTITIONS}
            for s, rows in splits.items():
                write(work/'data'/f'{s}.json', rows)
            write(work/'data/seal.json', {'data_hash':digest(splits),'lock_hash':file_hash(work/'lock.json'),'inputs':{},'counts':dict.fromkeys(PARTITIONS,1)})
            write(work/'qualification_gate.json', {'accepted':True,'fixture':'Synthetic test, not a real scientific approval'})
            final_epochs = []
            def fake_train(work, model, arm, seed, lr, weight, run_id, size=None, max_steps=-1, epochs=None):
                folder = Path(work)/'runs'/run_id
                for name, epoch in [('adapter',epochs or 2),('checkpoints/checkpoint-1',1),('checkpoints/checkpoint-2',2)]:
                    target = folder/name
                    write(target/'adapter_config.json', {'fixture':True})
                    write(target/'trainer_state.json', {'epoch':epoch})
                    save_file({'fixture':torch.tensor([seed],dtype=torch.float32)},str(target/'adapter_model.safetensors'))
                write(folder/'manifest.json', {'status':'complete','reload_parity':True,'adapter_hash':adapter_hash(folder/'adapter'),
                                               'identity':{'epochs':epochs or 2}})
                if run_id.startswith('final-'):
                    final_epochs.append(epochs)
                return folder
            def fake_eval(work, model, records, path, adapter=None):
                rows = []
                consistent = adapter is not None and 'consistency' in str(adapter)
                for r in records:
                    for axis in ('original',)+SYNTAX_AXES:
                        answer = 'A' if axis == 'original' or consistent else 'B'
                        rows.append({'id':r['id'],'axis':axis,'answer':answer,'gold':'A','correct':answer=='A',
                                     'subject':r['subject'],'family':'original' if axis=='original' else r['variants'][axis]['family']})
                write(path, {'complete':True,'results':rows,'fixture':'Synthetic test, not measured model results',
                             'identity':{'model':specs[model],'data_hash':digest(records),'code_hash':code_hash(),
                                         'adapter_hash':adapter_hash(adapter) if adapter else None}})
                return rows
            with patch('phase2_v3.experiment.train', side_effect=fake_train), patch('phase2_v3.experiment.evaluate',side_effect=fake_eval):
                experiment.pilot(work)
                self.assertTrue(read(work/'pilot_gate.json')['accepted'])
                for model in cfg['models']:
                    experiment.tune(work,model)
                experiment.seal_final(work)
                with self.assertRaises(ValueError):
                    experiment.tune(work,'qwen')
                experiment.final(work)
            self.assertEqual(final_epochs, [1]*18)
            metrics.report(work)
            stat = read(work/'reports/statistics.json')
            self.assertEqual(sum(c['primary'] for c in stat['comparisons']),4)
            self.assertTrue(all(c['n']==1 for c in stat['comparisons']))
            operations.package(work)
            self.assertEqual(len(read(work/'bundles/checksums.json')),19)
            self.assertTrue((work/'reports/joint_improvement.png').is_file())


if __name__ == '__main__':
    unittest.main()

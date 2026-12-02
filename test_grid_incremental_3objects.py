"""Regression tests for expanding any layer list without repeating SDAS work."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mcqa_relative_plan_3objects as plan


def test_extension():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)/'sdas'
        dataset = Path(tmp)/'data'
        root.mkdir()
        dataset.mkdir()
        (dataset/'metadata.json').write_text(json.dumps(dict(model='mock',dtype='float32')))
        args = SimpleNamespace(sdas_root=str(root),dataset=str(dataset),config=None,
                               seed=0,device='cpu',o_layers=[2],q_layers=[8],
                               ap_layers=[11],at_layers=[26])
        calls=[]

        def train(cmd,check):
            v=cmd[cmd.index('--variables')+1]
            start=cmd.index('--layers')+1
            end=cmd.index('--model')
            layers=[int(x) for x in cmd[start:end]]
            calls.extend((v,l) for l in layers)
            for l in layers:
                folder=root/'trained_handles'/f'{v}_L{l}'
                folder.mkdir(parents=True,exist_ok=True)
                (folder/'das.pt').touch()
                (folder/'metrics.json').write_text(json.dumps(dict(summary=dict(variable=v,layer=l,cal_iia=.9))))

        with patch.object(plan.subprocess,'run',train):
            plan.ensure_sdas(args)
            assert len(calls)==6
            configs=plan.configs_for(root,overrides=plan.overrides_for(args))
            assert len(configs)==1
            for stage,layer in [('AP',12),('O',6),('Q',9),('AT',27)]:
                calls.clear()
                previous={plan.tag_for(c) for c in configs}
                getattr(args,stage.lower()+'_layers').append(layer)
                plan.ensure_sdas(args)
                expected=plan.OBJECT_VARS if stage=='O' else (stage,)
                assert set(calls)=={(v,layer) for v in expected},calls
                configs=plan.configs_for(root,overrides=plan.overrides_for(args))
                current={plan.tag_for(c) for c in configs}
                assert previous < current
                assert len(current)==2*len(previous)
                calls.clear()
                plan.ensure_sdas(args)
                assert not calls
            assert len(configs)==16
            assert all(len({c[v] for v in plan.OBJECT_VARS})==1 for c in configs)
    print('PASS: AP, O, Q and AT extensions; repeated runs; shared O layer')


if __name__=='__main__':
    test_extension()

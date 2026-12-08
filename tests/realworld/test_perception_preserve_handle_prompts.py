"""初始化目录保护与把手 prompt 回退；不调用感知服务或设备。"""
import hashlib
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from gene_agent.realworld.microwave.handle_segmentation import segment_with_handle_fallback, HANDLE_PROMPTS
from tools.run.run_microwave_task1_realworld import _runtime_output_outside_perception


def inputs(tmp_path):
    image = tmp_path/'rgb.png'
    Image.fromarray(np.zeros((4, 5, 3),np.uint8)).save(image)
    return image, {'category':'handle', 'prompt':'user handle', 'mask_path':str(tmp_path/'handle.png')}


@pytest.mark.parametrize('winner', ['user handle', *HANDLE_PROMPTS, None])
def test_order_and_stop_at_first_valid_mask(tmp_path, winner):
    image, item = inputs(tmp_path); calls=[]
    def segment(server, path, rows):
        prompt=rows[0]['prompt']; calls.append(prompt)
        if prompt==winner:
            Image.fromarray(np.full((4,5),255,np.uint8)).save(rows[0]['mask_path'])
            return 200, {'ok':True, 'success':True}
        return 200, {'ok':True, 'success':False, 'results':[{'category':'handle','ok':False}]}
    code, result=segment_with_handle_fallback(segment,'server',image,[item])
    expected=['user handle', *HANDLE_PROMPTS]
    assert calls==expected[:expected.index(winner)+1] if winner else calls==expected
    assert result['ok'] is bool(winner)
    if winner: assert np.any(np.asarray(Image.open(item['mask_path'])))


@pytest.mark.parametrize('bad_mask', ['empty', 'wrong_size', 'missing'])
def test_http_success_with_invalid_mask_also_retries(tmp_path, bad_mask):
    image,item=inputs(tmp_path);calls=[]
    def segment(server,path,rows):
        calls.append(rows[0]['prompt'])
        if len(calls)==1:
            if bad_mask!='missing':Image.fromarray(np.zeros((4,5) if bad_mask=='empty' else (2,2),np.uint8)).save(item['mask_path'])
        else:Image.fromarray(np.full((4,5),255,np.uint8)).save(item['mask_path'])
        return 200, {'ok':True}
    _,result=segment_with_handle_fallback(segment,'server',image,[item])
    assert result['ok'] and calls==['user handle','brown handle']


def test_user_prompt_is_not_repeated_and_other_object_is_not_resegmented(tmp_path):
    image,item=inputs(tmp_path);item['prompt']='red handle'
    bowl={'category':'bowl','prompt':'bowl','mask_path':str(tmp_path/'bowl.png')};calls=[]
    def segment(server,path,rows):
        calls.append([r['prompt'] for r in rows])
        for row in rows:
            if row['category']=='bowl' or row['prompt']=='microwave handle':
                Image.fromarray(np.full((4,5),255,np.uint8)).save(row['mask_path'])
        return 200, {'ok':True,'success':len(calls)>1 and rows[0]['prompt']=='microwave handle',
            'results':[{'category':r['category'],'ok':r['category']=='bowl' or r['prompt']=='microwave handle'} for r in rows]}
    _,result=segment_with_handle_fallback(segment,'server',image,[bowl,item])
    assert result['ok'] and result['success']
    assert calls==[['bowl','red handle'],['brown handle'],['microwave handle']]
    assert np.any(np.asarray(Image.open(bowl['mask_path'])))


def test_other_objects_do_not_get_handle_prompts(tmp_path):
    calls=[];response={'ok':False}
    def segment(*args):calls.append(args);return 500,response
    assert segment_with_handle_fallback(segment,'server','unused',[{'category':'bowl'}])==(500,response)
    assert len(calls)==1


def test_runtime_output_never_writes_inside_initial_perception(tmp_path):
    initial=tmp_path/'perception';initial.mkdir();source=initial/'perception_setup.json';source.write_text('initial')
    before=hashlib.sha256(source.read_bytes()).hexdigest()
    config={'source_path':str(source),'perception_setup':{}}
    for output in [initial, initial/'observations']:
        resolved=_runtime_output_outside_perception(output,config,'all')
        assert not resolved.is_relative_to(initial)
        (resolved/'observations').mkdir(parents=True)
        (resolved/'observations'/'current.json').write_text('new frame')
    assert hashlib.sha256(source.read_bytes()).hexdigest()==before
    assert sorted(p.name for p in initial.iterdir())==['perception_setup.json']
    normal=tmp_path/'run'
    assert _runtime_output_outside_perception(normal,config,'all')==normal

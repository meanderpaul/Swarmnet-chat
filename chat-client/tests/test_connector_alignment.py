import json, os, sys, tempfile, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'swarmnet')); sys.path.insert(0,str(ROOT/'chat-client'))
from swarmnet_core import meshlink, roles
from swarmnet_core.planner import NodeBudget, make_plan

class ConnectorAlignmentTests(unittest.TestCase):
    def test_chat_role_and_coordinator_label_not_trusted(self):
        self.assertEqual(roles.clean_role('chat'),'chat')
        self.assertEqual(roles.clean_role('coordinator',allow_coordinator=False),'node')
        hb=meshlink.clean_mesh_heartbeat({'node_id':'aabbccdd11','name':'x','role':'chat','trainer':{}})
        self.assertEqual(hb['role'],'chat')
    def test_swarm_and_validated_assignment_pass_filter(self):
        a={'job_id':'j1','key':'k1','rank':1,'world_size':2,'stage_pins':['a'*16,'b'*16],'master_port':29500,'layer_start':4,'layer_end':8,'first':False,'last':True,'model':'org/model','dataset':'data/train.jsonl','seq_len':128,'micro_batch':1,'grad_accum':1,'steps':10,'lr':0.001,'lora_r':8,'lora_alpha':16,'save_every':5,'lora_targets':['q_proj'],'vram_cap_gb':8,'resume':False}
        out=meshlink.filter_mesh_response({'settings':{},'swarm':{'coordinators':[]},'assignment':a,'update':{'x':1}})
        self.assertEqual(out['assignment']['stage_pins'],a['stage_pins']); self.assertIn('swarm',out); self.assertIsNone(out['update'])
        bad=dict(a,stage_pins=['nope','b'*16]); self.assertIsNone(meshlink.filter_mesh_response({'assignment':bad})['assignment'])
    def test_internet_host_default_and_explicit_no(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d); (home/'mesh').mkdir(); (home/'mesh'/'swarm.json').write_text('{}')
            self.assertTrue(meshlink.read_internet(home)['host'])
            meshlink.write_internet(home,host=False)
            self.assertFalse(meshlink.read_internet(home)['host'])
    def test_mesh_only_node_cannot_lead(self):
        nodes=[NodeBudget('mesh','mesh',8,can_lead=False)]
        cfg={'num_hidden_layers':8,'hidden_size':1024,'intermediate_size':2048,'num_attention_heads':8,'vocab_size':32000}
        self.assertIn('first training stage',make_plan(cfg,nodes,'org/model').message)
    def test_protocols_and_package_exclusions(self):
        mesh=''.join(p.read_text(errors='ignore') for p in (ROOT/'swarmnet'/'mesh').glob('*.go'))
        for proto in ['hello','model','msg','node','status','coord','pipe']:
            self.assertIn(f'/swarmnet/{proto}/1.0.0',mesh)
        make=(ROOT/'chat-client'/'make_update.py').read_text()
        for name in ['dashboard.html','coordinator.py','panel.py']: self.assertIn(name,make)
        self.assertIn('SWARMNET_ROLE="chat"',(ROOT/'chat-client'/'chat_app.py').read_text())
if __name__=='__main__': unittest.main()

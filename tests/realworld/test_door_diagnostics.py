import numpy as np
from gene_agent.realworld.microwave.door_diagnostics import reach_envelope


def test_exact_target_outside_reach_is_distinct_from_tolerance_feasibility():
    target=np.array([[-.4346483271,-.8980240300,.06807109,.3490362587],
        [-.9005574789,.4341211284,-.0231316465,.3327608037],
        [-.008778324,-.0713560606,-.9974122787,.1631631938],[0.,0.,0.,1.]])
    shoulder=np.array([.2405/np.sqrt(2),0.,.2405/np.sqrt(2)])
    result=reach_envelope(shoulder,[0.,0.,.3112],target,.466,.005,.05)
    assert result['exact_target_outside_envelope']
    assert abs(result['required_shoulder_wrist_m']-.482268169)<1e-8
    assert not result['tolerance_target_outside_envelope']
    assert .001<result['tolerance_envelope_margin_m']<.0012
    assert 'unknown' in result['tolerance_feasibility']


def test_clear_violation_remains_outside_after_tolerances():
    target=np.eye(4);target[:3,3]=[1.,0.,.3]
    result=reach_envelope([0,0,0],[0,0,.3],target,.5,.005,.05)
    assert result['tolerance_target_outside_envelope']

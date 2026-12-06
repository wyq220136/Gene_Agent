import math
import pytest
from gene_agent.realworld.microwave.door_checkpoint_control import remaining_push_command, measured_angle_handoff
from tests.realworld.test_door_continuous_push import scene


@pytest.mark.parametrize('actual,target,gain',[(45.,85.,1.),(50.,78.,.8),(35.,85.,1.),(85.,85.,1/3),(90.,90.,1/3.25)])
def test_feedback_output_reduces_for_excess_response_and_never_pushes_back(actual,target,gain):
    result=remaining_push_command(*map(math.radians,[25.,45.,actual,85.]))
    assert math.degrees(result['command_target_rad'])==pytest.approx(target)
    assert result['output_gain']==pytest.approx(gain)
    assert result['command_delta_rad']>=0


@pytest.mark.parametrize('actual',[60.,85.,92.])
def test_second_checkpoint_hands_off_actual_error_without_angle_failure(actual):
    result=measured_angle_handoff(scene(2,actual,.2),nominal_rad=math.radians(85),tolerance_rad=math.radians(5))
    assert result.passed
    assert result.evidence['signed_error_deg']==pytest.approx(actual-85)
    assert result.evidence['completion_semantics']=='measured_angle_handoff'


def test_prediction_is_not_relabelled_as_observed_handoff():
    assert not measured_angle_handoff(scene(2,85,.2),nominal_rad=math.radians(85),
        tolerance_rad=math.radians(5),predicted=True).passed

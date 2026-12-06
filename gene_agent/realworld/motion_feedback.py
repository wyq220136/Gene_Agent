"""受控的反馈停机请求，与异常失败及计划终点完成分开记录。"""

class MotionFeedbackStop(RuntimeError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = dict(evidence)
        self.robot_stopped = False

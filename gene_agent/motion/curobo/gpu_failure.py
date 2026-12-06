"""CUDA图/上下文失效不是候选不可达；保留首错，不继续复用失效实例。"""

class CuroboGpuStateError(RuntimeError):
    def __init__(self, message, *, requires_new_process=False):
        super().__init__(message)
        self.requires_new_process = bool(requires_new_process)


def is_gpu_state_error(error):
    if isinstance(error, CuroboGpuStateError):
        return True
    message = str(error).lower()
    graph_reset = ("cuda graph" in message or "cudagraph" in message) and "reset" in message
    return graph_reset or any(token in message for token in (
        "illegal memory access", "illegal address", "device-side assert",
        "cuda error: unspecified launch failure"))


def gpu_state_error(error):
    if isinstance(error, CuroboGpuStateError):
        return error
    message = str(error)
    # Graph重置失败不等于上下文已损坏；700/断言失败不能在同一进程里重建恢复。
    fatal_context = any(token in message.lower() for token in (
        "illegal memory access", "illegal address", "device-side assert",
        "cuda error: unspecified launch failure"))
    return CuroboGpuStateError(f"cuRobo GPU状态失效：{type(error).__name__}: {message}",
                              requires_new_process=fatal_context)
